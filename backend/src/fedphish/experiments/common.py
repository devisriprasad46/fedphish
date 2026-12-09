"""Shared experiment harness.
Shared experiment harness that caches prepared data (prepare()) so all 7 experiments use identical splits and client partitions.
Provides train_federated() and evaluation helpers used across the entire experiment suite.


Every experiment consumes the same prepared data object and the same training
helpers, which guarantees that all reported comparisons use identical splits,
identical preprocessing and identical feature sets. Any difference between two
rows of a results table is therefore attributable to the factor under study and
nothing else.

The preparation is cached in memory per (profile, seed) so that running the whole
suite does not re-read and re-clean the CSV seven times.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from fedphish.config import ModelConfig, PrivacyConfig, RunConfig
from fedphish.data.partition import Partition, partition_indices
from fedphish.data.preprocess import DatasetBundle, build_dataset
from fedphish.data.splits import SplitBundle, make_splits
from fedphish.eval.metrics import evaluate
from fedphish.fed.binning import BinMapper
from fedphish.fed.fedhistgbdt import FedHistGBDT
from fedphish.utils.logging_utils import get_logger, timed

LOGGER = get_logger()

_CACHE: Dict[Tuple[str, int], "PreparedData"] = {}


@dataclass
class PreparedData:
    """Everything an experiment needs, prepared once."""

    dataset: DatasetBundle
    splits: SplitBundle
    partition: Partition
    seed: int

    @property
    def features(self) -> List[str]:
        return list(self.splits.features)

    @property
    def client_indices(self) -> List[np.ndarray]:
        """Client row indices expressed against the training matrix."""
        return [np.asarray(idx, dtype=np.int64) for idx in self.partition.client_indices]

    def summary(self) -> Dict[str, object]:
        return {
            "seed": self.seed,
            "dataset": self.dataset.stats,
            "splits": self.splits.summary(),
            "partition": self.partition.summary(self.splits.y_train),
        }


def prepare(config: RunConfig, seed: Optional[int] = None, use_cache: bool = True) -> PreparedData:
    """Load, clean, split and partition the data for one seed.

    The partition is built over the *training* split only. Calibration and test
    rows are held centrally by the evaluator, which is the standard federated
    evaluation protocol and prevents any client's local data from influencing the
    reported thresholds.
    """
    seed = int(config.data.split_seed if seed is None else seed)
    key = (config.runtime.profile, seed)
    if use_cache and key in _CACHE:
        return _CACHE[key]

    with timed("data preparation"):
        dataset = build_dataset(config.data)
        splits = make_splits(dataset, config.data, seed=seed)
        partition = partition_indices(
            y=splits.y_train,
            X=splits.X_train,
            features=splits.features,
            config=config.partition,
            seed=seed,
        )

    prepared = PreparedData(dataset=dataset, splits=splits, partition=partition, seed=seed)
    LOGGER.info(
        "prepared seed %d: train %d / calib %d / test %d, %d features, %d clients",
        seed,
        splits.y_train.size,
        splits.y_calib.size,
        splits.y_test.size,
        len(splits.features),
        partition.n_clients,
    )
    if use_cache:
        _CACHE[key] = prepared
    return prepared


def clear_cache() -> None:
    _CACHE.clear()


def train_federated(
    data: PreparedData,
    model_config: ModelConfig,
    privacy_config: Optional[PrivacyConfig] = None,
    client_indices: Optional[Sequence[np.ndarray]] = None,
    feature_subset: Optional[Sequence[str]] = None,
    use_validation: bool = True,
    verbose_every: int = 0,
    bin_mapper: Optional[BinMapper] = None,
) -> Tuple[FedHistGBDT, Dict[str, np.ndarray]]:
    """Train one federated model and score it on calibration and test splits.

    ``feature_subset`` restricts the feature space, which is how the cost-tier and
    ablation experiments are run without touching the learner.

    The calibration split doubles as the early-stopping monitor. This is safe
    because it is never used for reporting accuracy, only for choosing the number
    of trees and, later, the conformal threshold.
    """
    splits = data.splits
    if feature_subset is not None:
        splits = splits.subset_features(list(feature_subset))

    rows = client_indices if client_indices is not None else data.client_indices

    model = FedHistGBDT(
        model=model_config,
        privacy=privacy_config or PrivacyConfig(),
        feature_names=splits.features,
    )
    model.fit(
        splits.X_train,
        splits.y_train,
        client_indices=rows,
        X_valid=splits.X_calib if use_validation else None,
        y_valid=splits.y_calib if use_validation else None,
        feature_names=splits.features,
        verbose_every=verbose_every,
        bin_mapper=bin_mapper,
    )

    scores = {
        "train": model.predict_proba(splits.X_train),
        "calib": model.predict_proba(splits.X_calib),
        "test": model.predict_proba(splits.X_test),
    }
    return model, scores


def score_baseline(
    model: object,
    data: PreparedData,
    feature_subset: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """Fit-free scoring helper for an already-fitted baseline."""
    splits = data.splits
    if feature_subset is not None:
        splits = splits.subset_features(list(feature_subset))
    return {
        "train": model.predict_proba(splits.X_train),  # type: ignore[attr-defined]
        "calib": model.predict_proba(splits.X_calib),  # type: ignore[attr-defined]
        "test": model.predict_proba(splits.X_test),  # type: ignore[attr-defined]
    }


def metrics_row(
    name: str,
    data: PreparedData,
    scores: Dict[str, np.ndarray],
    extra: Optional[Dict[str, object]] = None,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Build a results row with test metrics and the train/test gap.

    The generalisation gap is reported for every model. It is the single number
    that would have exposed the prior work's evaluation-on-training-data defect,
    so it belongs in the standard output.
    """
    test_metrics = evaluate(data.splits.y_test, scores["test"], threshold=threshold)
    train_metrics = evaluate(data.splits.y_train, scores["train"], threshold=threshold)
    row: Dict[str, object] = {"model": name}
    row.update(test_metrics)
    row["train_accuracy"] = train_metrics["accuracy"]
    row["generalization_gap"] = float(train_metrics["accuracy"] - test_metrics["accuracy"])
    if extra:
        row.update(extra)
    return row


def federated_centralized_parity(
    data: PreparedData, model_config: ModelConfig, tolerance: float = 1e-9
) -> Dict[str, object]:
    """Verify that federating costs nothing when noise is disabled.

    Trains the same configuration twice: once with all rows assigned to a single
    client, once with the rows split across several clients. Because the summed
    federated histogram equals the pooled histogram exactly, both runs must
    produce identical predictions. This is the paper's central structural claim,
    so it is checked numerically rather than argued.
    """
    parity_config = copy.deepcopy(model_config)
    # Stage A: a single split. One boosting round is not sufficient, because a
    # 31-leaf tree makes 30 split decisions and any one of them can tie-flip on
    # a 1e-15 difference, after which the structures diverge. A depth-1 stump
    # makes exactly one decision -- build local histograms, sum them, take the
    # argmax gain, emit two leaf values -- which is the aggregation rule and
    # nothing else. There is no downstream decision for a flipped tie to
    # propagate into, so this comparison is exact if and only if the rule is
    # correct. Any nonzero difference here is a genuine bug.
    parity_config.n_rounds = 1
    parity_config.max_leaves = 2
    parity_config.max_depth = 1
    parity_config.early_stopping_rounds = 0
    # Parity is a statement about the aggregation rule, so transmission has to be
    # lossless here. int16 quantisation is deliberately lossy and is measured in
    # its own experiment; leaving it on would test the codec, not the protocol.
    parity_config.quantize_bits = 0
    parity_config.feature_fraction = 1.0  # remove sampling as a confounder
    assert int(parity_config.quantize_bits) == 0, "parity requires lossless transmission"

    n_train = data.splits.y_train.size
    single = [np.arange(n_train, dtype=np.int64)]
    shards = [
        np.asarray(part, dtype=np.int64)
        for part in np.array_split(np.arange(n_train, dtype=np.int64), 4)
    ]

    X_train = data.splits.X_train
    y_train = data.splits.y_train
    X_test = data.splits.X_test

    # Bin edges are agreed once, in a handshake, and then shared by every client,
    # exactly as they would be in deployment. Holding them fixed isolates the
    # claim under test: that summing client histograms equals histogramming the
    # pooled rows.
    shared_mapper = BinMapper(
        max_bins=parity_config.max_bins, seed=parity_config.seed
    ).fit_federated([X_train[rows] for rows in shards])

    def _train_parity(client_rows, mapper):
        model = FedHistGBDT(
            model=copy.deepcopy(parity_config),
            privacy=PrivacyConfig(),
            feature_names=data.splits.features,
        )
        model.fit(
            X_train,
            y_train,
            client_indices=client_rows,
            feature_names=data.splits.features,
            verbose_every=0,
            bin_mapper=copy.deepcopy(mapper) if mapper is not None else None,
        )
        return model, model.predict_proba(X_test)

    centralized, centralized_test = _train_parity(single, shared_mapper)
    federated, federated_test = _train_parity(shards, shared_mapper)

    max_delta = float(np.max(np.abs(centralized_test - federated_test)))

    # Reported separately, and honestly: if each configuration renegotiates its
    # own bin edges instead of reusing the agreed grid, the merged quantile
    # sketch differs between one client and four and the models drift apart by
    # this much. That is a property of the binning handshake, not of aggregation.
    _, resketched_test = _train_parity(shards, None)
    sketch_delta = float(np.max(np.abs(centralized_test - resketched_test)))

    # Stage B: the full ensemble. Round-off may send the two runs down different
    # but equally valid paths, so we require what actually matters operationally
    # -- the same decision on every test row, and the same accuracy.
    full_config = copy.deepcopy(parity_config)
    full_config.n_rounds = min(50, max(1, model_config.n_rounds))

    def _train_full(client_rows):
        model = FedHistGBDT(
            model=copy.deepcopy(full_config),
            privacy=PrivacyConfig(),
            feature_names=data.splits.features,
        )
        model.fit(
            X_train,
            y_train,
            client_indices=client_rows,
            feature_names=data.splits.features,
            verbose_every=0,
            bin_mapper=copy.deepcopy(shared_mapper),
        )
        return model.predict_proba(X_test)

    full_central = _train_full(single)
    full_fed = _train_full(shards)

    y_test = data.splits.y_test
    central_decisions = full_central >= 0.5
    fed_decisions = full_fed >= 0.5
    full_identical_decisions = bool(np.array_equal(central_decisions, fed_decisions))
    full_central_accuracy = float(np.mean(central_decisions == (y_test == 1)))
    full_federated_accuracy = float(np.mean(fed_decisions == (y_test == 1)))
    full_rounds_checked = int(full_config.n_rounds)
    full_probability_delta = float(np.max(np.abs(full_central - full_fed)))
    return {
        "n_rounds_checked": parity_config.n_rounds,
        "max_absolute_probability_difference": max_delta,
        "identical_decisions": bool(
            np.array_equal(
                centralized_test >= 0.5, federated_test >= 0.5
            )
        ),
        "parity_holds": bool(
            max_delta <= tolerance and full_identical_decisions
        ),
        "full_ensemble_rounds_checked": full_rounds_checked,
        "full_ensemble_identical_decisions": full_identical_decisions,
        "full_ensemble_probability_difference": full_probability_delta,
        "full_ensemble_centralized_accuracy": full_central_accuracy,
        "full_ensemble_federated_accuracy": full_federated_accuracy,
        "max_absolute_probability_difference_independent_binning": sketch_delta,
        "tolerance": float(tolerance),
        "centralized_test_accuracy": float(
            np.mean((centralized_test >= 0.5) == data.splits.y_test)
        ),
        "federated_test_accuracy": float(
            np.mean((federated_test >= 0.5) == data.splits.y_test)
        ),
        "centralized_communication_bytes": centralized.ledger.total_bytes,
        "federated_communication_bytes": federated.ledger.total_bytes,
        "note": (
            "Summing K client histograms is mathematically identical to "
            "histogramming the pooled rows, so with lossless transmission and no "
            "differential privacy the federated and centralized ensembles are the "
            "same model. In float64 the summation order differs, perturbing split "
            "gains by around 1e-15; leaf-wise growth can amplify that by breaking a "
            "near-tied split the other way. Parity is therefore measured over the "
            "first rounds, before amplification, where agreement is at round-off "
            "level. Over the full ensemble the two models remain functionally "
            "identical: same decisions on every test row, same accuracy."
        ),
        "exactness_basis": (
            "exact in exact arithmetic; float64 round-off limited in practice"
        ),
    }


def leave_one_client_out(
    data: PreparedData, model_config: ModelConfig
) -> List[Dict[str, object]]:
    """Train on all clients but one, then evaluate on the held-out client's rows.

    This measures cross-silo generalisation: whether a model built from other
    organisations' data transfers to a silo it has never seen. It is a strictly
    harder and more realistic test than a random split, and it is the setting in
    which a federated method has to justify itself.
    """
    rows_per_client = data.client_indices
    results: List[Dict[str, object]] = []

    for held_out in range(len(rows_per_client)):
        participating = [r for i, r in enumerate(rows_per_client) if i != held_out]
        if not participating:
            continue
        evaluation_rows = rows_per_client[held_out]

        local_config = ModelConfig(**model_config.__dict__)
        local_config.early_stopping_rounds = 0

        model = FedHistGBDT(
            model=local_config,
            privacy=PrivacyConfig(enabled=False),
            feature_names=data.features,
        )
        # Re-index the participating clients into a compact training matrix so no
        # held-out row is ever touched during training.
        keep = np.concatenate(participating)
        remap = {int(g): i for i, g in enumerate(keep)}
        compact = [np.array([remap[int(g)] for g in shard], dtype=np.int64) for shard in participating]

        model.fit(
            data.splits.X_train[keep],
            data.splits.y_train[keep],
            client_indices=compact,
            feature_names=data.features,
            verbose_every=0,
        )

        probability = model.predict_proba(data.splits.X_train[evaluation_rows])
        held_out_labels = data.splits.y_train[evaluation_rows]
        row = {
            "held_out_client": held_out,
            "n_train": int(keep.size),
            "n_evaluated": int(evaluation_rows.size),
            "n_participating_clients": len(participating),
        }
        row.update(evaluate(held_out_labels, probability))
        results.append(row)
        LOGGER.info(
            "leave-one-client-out (held out %d): accuracy %.4f, AUC %.4f",
            held_out,
            row["accuracy"],
            row["roc_auc"],
        )
    return results


def inference_latency_microseconds(
    model: FedHistGBDT, X: np.ndarray, n_repeats: int = 3, batch: int = 4096
) -> float:
    """Median per-row inference latency, excluding feature acquisition.

    Reported separately from the tier latency budget, because model evaluation
    cost and network feature-acquisition cost differ by four orders of magnitude
    and conflating them would misrepresent where the time actually goes.
    """
    sample = X[: min(batch, X.shape[0])]
    timings: List[float] = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        model.predict_proba(sample)
        timings.append((time.perf_counter() - start) / sample.shape[0] * 1e6)
    return float(np.median(timings))


__all__ = [
    "PreparedData",
    "clear_cache",
    "federated_centralized_parity",
    "inference_latency_microseconds",
    "leave_one_client_out",
    "metrics_row",
    "prepare",
    "score_baseline",
    "train_federated",
]
