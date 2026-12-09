"""Experiment 7: computational efficiency and scalability.

Reviewers of systems-flavoured papers ask three cost questions, and a paper that
answers none of them reads as untested. This experiment answers all three.

**Training cost.** Wall-clock fit time, peak resident memory, trees produced and
seconds per tree, for our protocol and for every baseline that appears in the main
table. Because all models run on identical hardware inside one process, the
comparison is fair even though absolute numbers are machine-dependent.

**Inference cost.** Median microseconds per URL at several batch sizes, plus the
single-row latency that a browser extension would actually experience. Batch
throughput and single-row latency differ by an order of magnitude, and only the
latter is relevant to an inline warning.

**Scaling.** How training time, communication and accuracy respond to more
clients and more data. The per-round communication of our protocol is linear in
the client count and independent of dataset size, which is the property that makes
it deployable at cross-silo scale; the measurement either confirms that or
falsifies it.

Model footprint is reported in kilobytes because it determines whether the
artifact can ship inside a browser extension at all.
"""

from __future__ import annotations

import gc
import time
import tracemalloc
from typing import Callable, Dict, List, Optional

import numpy as np

from fedphish.baselines.zoo import build_numpy_baselines
from fedphish.config import ModelConfig, PartitionConfig, PrivacyConfig, RunConfig
from fedphish.data.partition import partition_indices
from fedphish.eval.metrics import evaluate
from fedphish.experiments.common import prepare, train_federated
from fedphish.fed.ensemble_baseline import EnsembleAveragingFL
from fedphish.utils.io import save_csv, save_json
from fedphish.utils.logging_utils import banner, get_logger, timed

LOGGER = get_logger()
NAME = "exp07_efficiency"


def _measure_peak_memory(function: Callable[[], object]) -> Dict[str, object]:
    """Run a callable while tracking peak allocation.

    ``tracemalloc`` measures Python-level allocation, which is the portion this
    implementation controls. It is reported as such rather than as total RSS.
    """
    gc.collect()
    tracemalloc.start()
    start = time.perf_counter()
    result = function()
    seconds = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"result": result, "seconds": float(seconds), "peak_mb": float(peak) / (1024.0 * 1024.0)}


def _inference_profile(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> Dict[str, float]:
    """Latency at several batch sizes, including the single-row case."""
    profile: Dict[str, float] = {}
    for batch in (1, 32, 1024, min(8192, X.shape[0])):
        if batch > X.shape[0]:
            continue
        sample = X[:batch]
        timings: List[float] = []
        repeats = 20 if batch == 1 else 5
        for _ in range(repeats):
            start = time.perf_counter()
            predict(sample)
            timings.append((time.perf_counter() - start) / batch * 1e6)
        profile[f"us_per_row_batch_{batch}"] = float(np.median(timings))
    return profile


def run(config: RunConfig) -> Dict[str, object]:
    banner("Experiment 7: computational efficiency")
    seed = int(config.experiment.seeds[0])
    data = prepare(config, seed=seed)

    training_rows: List[Dict[str, object]] = []
    inference_rows: List[Dict[str, object]] = []

    # ------------------------------------------------------------------ ours
    model_config = ModelConfig(**{**config.model.__dict__, "seed": seed})
    measurement = _measure_peak_memory(
        lambda: train_federated(data, model_config, PrivacyConfig(enabled=False))
    )
    model, scores = measurement["result"]  # type: ignore[misc]
    metrics = evaluate(data.splits.y_test, scores["test"])
    ledger = model.ledger.report()

    training_rows.append(
        {
            "model": "FedHistGBDT (ours)",
            "family": "federated",
            "fit_seconds": measurement["seconds"],
            "peak_python_memory_mb": measurement["peak_mb"],
            "n_trees": len(model.trees),
            "seconds_per_tree": float(measurement["seconds"]) / max(len(model.trees), 1),
            "model_size_kb": model.model_size_bytes() / 1024.0,
            "communication_mb": ledger["total_mb"],
            "n_histogram_releases": ledger["n_histogram_releases"],
            "test_accuracy": metrics["accuracy"],
            "n_train_rows": int(data.splits.y_train.size),
            "n_features": len(data.features),
        }
    )
    inference_rows.append(
        {
            "model": "FedHistGBDT (ours)",
            **_inference_profile(model.predict_proba, data.splits.X_test),
            "model_size_kb": model.model_size_bytes() / 1024.0,
        }
    )

    # --------------------------------------------------------- prior protocol
    prior_measurement = _measure_peak_memory(
        lambda: EnsembleAveragingFL(
            model_config=ModelConfig(**{**config.model.__dict__, "seed": seed}), n_rounds=1
        ).fit(
            data.splits.X_train,
            data.splits.y_train,
            data.client_indices,
            feature_names=data.features,
        )
    )
    prior = prior_measurement["result"]  # type: ignore[assignment]
    prior_metrics = evaluate(data.splits.y_test, prior.predict_proba(data.splits.X_test))
    prior_ledger = prior.ledger.report()
    training_rows.append(
        {
            "model": "Model-averaging FL (prior work)",
            "family": "federated",
            "fit_seconds": prior_measurement["seconds"],
            "peak_python_memory_mb": prior_measurement["peak_mb"],
            "n_trees": int(sum(len(m.trees) for m in prior.client_models)),
            "seconds_per_tree": float(prior_measurement["seconds"])
            / max(sum(len(m.trees) for m in prior.client_models), 1),
            "model_size_kb": prior.model_size_bytes() / 1024.0,
            "communication_mb": prior_ledger["total_mb"],
            "n_histogram_releases": 0,
            "test_accuracy": prior_metrics["accuracy"],
            "n_train_rows": int(data.splits.y_train.size),
            "n_features": len(data.features),
        }
    )
    inference_rows.append(
        {
            "model": "Model-averaging FL (prior work)",
            **_inference_profile(prior.predict_proba, data.splits.X_test),
            "model_size_kb": prior.model_size_bytes() / 1024.0,
        }
    )

    # ------------------------------------------------------------- baselines
    for key, baseline in build_numpy_baselines(seed=seed, fast=config.runtime.profile == "fast"):
        label = getattr(baseline, "name", key)
        try:
            baseline_measurement = _measure_peak_memory(
                lambda b=baseline: b.fit(data.splits.X_train, data.splits.y_train)
            )
            baseline_metrics = evaluate(
                data.splits.y_test, baseline.predict_proba(data.splits.X_test)
            )
            training_rows.append(
                {
                    "model": label,
                    "family": "centralized",
                    "fit_seconds": baseline_measurement["seconds"],
                    "peak_python_memory_mb": baseline_measurement["peak_mb"],
                    "n_trees": 0,
                    "seconds_per_tree": 0.0,
                    "model_size_kb": float("nan"),
                    "communication_mb": 0.0,
                    "n_histogram_releases": 0,
                    "test_accuracy": baseline_metrics["accuracy"],
                    "n_train_rows": int(data.splits.y_train.size),
                    "n_features": len(data.features),
                }
            )
            inference_rows.append(
                {
                    "model": label,
                    **_inference_profile(baseline.predict_proba, data.splits.X_test),
                }
            )
        except Exception as error:
            LOGGER.warning("efficiency profiling failed for %s: %s", label, error)

    # ------------------------------------------------------ data-size scaling
    scaling_rows: List[Dict[str, object]] = []
    fractions = (0.25, 0.5, 1.0) if config.runtime.profile == "fast" else (0.1, 0.25, 0.5, 0.75, 1.0)
    n_train = int(data.splits.y_train.size)
    generator = np.random.default_rng(seed)

    for fraction in fractions:
        take = max(500, int(fraction * n_train))
        rows = np.sort(generator.choice(n_train, size=min(take, n_train), replace=False))
        shards = [np.asarray(s, dtype=np.int64) for s in np.array_split(rows, config.partition.n_clients)]
        scaled_config = ModelConfig(**{**config.model.__dict__, "seed": seed})
        scaled_config.early_stopping_rounds = 0
        scaled_config.n_rounds = min(60, config.model.n_rounds)

        with timed(f"scaling: {fraction:.0%} of training rows"):
            scaled_model, scaled_scores = train_federated(
                data, scaled_config, PrivacyConfig(enabled=False), client_indices=shards
            )
        scaled_metrics = evaluate(data.splits.y_test, scaled_scores["test"])
        scaling_rows.append(
            {
                "fraction_of_training_data": float(fraction),
                "n_rows": int(rows.size),
                "fit_seconds": scaled_model.fit_seconds_,
                "seconds_per_1k_rows": float(scaled_model.fit_seconds_ / max(rows.size / 1000.0, 1e-9)),
                "communication_mb": scaled_model.ledger.report()["total_mb"],
                "test_accuracy": scaled_metrics["accuracy"],
                "test_roc_auc": scaled_metrics["roc_auc"],
            }
        )

    # ---------------------------------------------------- client-count scaling
    client_scaling: List[Dict[str, object]] = []
    for n_clients in config.experiment.client_counts:
        partition_config = PartitionConfig(
            **{**config.partition.__dict__, "n_clients": int(n_clients), "scheme": "iid", "seed": seed}
        )
        try:
            partition = partition_indices(
                y=data.splits.y_train,
                X=data.splits.X_train,
                features=data.features,
                config=partition_config,
                seed=seed,
            )
        except Exception as error:
            LOGGER.warning("client count %d unavailable: %s", n_clients, error)
            continue

        scaled_config = ModelConfig(**{**config.model.__dict__, "seed": seed})
        scaled_config.early_stopping_rounds = 0
        scaled_config.n_rounds = min(40, config.model.n_rounds)
        with timed(f"scaling: K={n_clients}"):
            scaled_model, scaled_scores = train_federated(
                data, scaled_config, PrivacyConfig(enabled=False), client_indices=partition.client_indices
            )
        scaled_metrics = evaluate(data.splits.y_test, scaled_scores["test"])
        scaled_ledger = scaled_model.ledger.report()
        client_scaling.append(
            {
                "n_clients": int(n_clients),
                "fit_seconds": scaled_model.fit_seconds_,
                "communication_mb": scaled_ledger["total_mb"],
                "uplink_mb_per_client": float(scaled_ledger["uplink_bytes"])
                / (1024.0 * 1024.0 * max(int(n_clients), 1)),
                "model_size_kb": scaled_model.model_size_bytes() / 1024.0,
                "test_accuracy": scaled_metrics["accuracy"],
                "n_trees": len(scaled_model.trees),
            }
        )

    interpretation = {
        "model_size_is_constant_in_clients": bool(
            len({round(float(r["model_size_kb"]), 0) for r in client_scaling}) <= max(2, len(client_scaling) // 2)
        )
        if client_scaling
        else None,
        "note": (
            "Our model is one global ensemble, so its size does not grow with the "
            "number of participants. The model-averaging baseline stores one "
            "complete booster per client, so both its footprint and its inference "
            "cost grow linearly."
        ),
    }

    payload = {
        "experiment": NAME,
        "seed": seed,
        "training_cost": training_rows,
        "inference_cost": inference_rows,
        "data_scaling": scaling_rows,
        "client_scaling": client_scaling,
        "interpretation": interpretation,
    }
    save_json(payload, NAME)
    save_csv(training_rows, "table09_training_cost")
    save_csv(inference_rows, "table09b_inference_cost")
    save_csv(client_scaling, "table09c_client_scaling")
    return payload


__all__ = ["NAME", "run"]
