"""Experiment 5: component ablations.

An ablation table is how a reviewer checks that each design decision earns its
place. Every arm below removes or replaces exactly one component and holds
everything else fixed, so each row is attributable.

Arms
----
``full``                    the complete method
``no_engineered``           drop the 14 engineered ratio features
``median_impute``           replace NaN-aware binning with train-median imputation,
                            the treatment used by the prior work
``no_missing_indicators``   drop the explicit missingness indicator columns
``no_feature_sampling``     use every feature at every tree instead of sampling
``no_quantization``         send float64 histograms instead of int16
``no_sibling_subtraction``  build both children's histograms instead of one
``bins_16/32/128``          vary the histogram resolution
``depth_4/6``               vary the depth cap
``no_early_stopping``       train the full round budget regardless of validation
``with_duplicates``         keep the 1,240 duplicate rows and split afterwards

The last arm is not a hyperparameter study. It quantifies the evaluation defect
in the prior work: when duplicates survive into both training and test, the
reported accuracy rises even though the model is unchanged. Putting a number on
that inflation is the most direct way to justify why the headline figure here is
lower than the one it replaces.

Communication-affecting arms report megabytes alongside accuracy, because the
contribution is a cost/accuracy claim and an ablation that ignores cost cannot
support it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np

from fedphish.config import DataConfig, ModelConfig, PrivacyConfig, RunConfig
from fedphish.data.engineering import ENGINEERED_FEATURES
from fedphish.data.preprocess import build_dataset, median_impute
from fedphish.data.splits import make_splits
from fedphish.data.partition import partition_indices
from fedphish.eval.metrics import evaluate
from fedphish.experiments.common import PreparedData, metrics_row, prepare, train_federated
from fedphish.utils.io import save_csv, save_json
from fedphish.utils.logging_utils import banner, get_logger, timed

LOGGER = get_logger()
NAME = "exp05_ablation"


def _prepare_variant(config: RunConfig, seed: int, **data_overrides) -> PreparedData:
    """Build a dataset with modified data-layer settings."""
    data_config = DataConfig(**{**config.data.__dict__, **data_overrides})
    dataset = build_dataset(data_config)
    splits = make_splits(dataset, data_config, seed=seed)
    partition = partition_indices(
        y=splits.y_train,
        X=splits.X_train,
        features=splits.features,
        config=config.partition,
        seed=seed,
    )
    return PreparedData(dataset=dataset, splits=splits, partition=partition, seed=seed)


def run(config: RunConfig) -> Dict[str, object]:
    banner("Experiment 5: ablation study")
    seeds = list(config.experiment.seeds)[: max(1, min(3, len(config.experiment.seeds)))]
    rows: List[Dict[str, object]] = []

    def record(
        arm: str,
        description: str,
        data: PreparedData,
        model_config: ModelConfig,
        feature_subset: Optional[List[str]] = None,
        seed: int = 0,
    ) -> Dict[str, object]:
        model, scores = train_federated(
            data,
            model_config,
            PrivacyConfig(enabled=False),
            feature_subset=feature_subset,
        )
        row = metrics_row(
            arm,
            data,
            scores,
            extra={
                "arm": arm,
                "description": description,
                "seed": seed,
                "n_features": len(feature_subset) if feature_subset else len(data.features),
                "n_trees": len(model.trees),
                "communication_mb": model.ledger.report()["total_mb"],
                "fit_seconds": model.fit_seconds_,
                "model_size_kb": model.model_size_bytes() / 1024.0,
            },
        )
        row.pop("model", None)
        rows.append(row)
        LOGGER.info(
            "%-26s accuracy %.4f | AUC %.4f | %.2f MB",
            arm,
            row["accuracy"],
            row["roc_auc"],
            row["communication_mb"],
        )
        return row

    for seed in seeds:
        base_data = prepare(config, seed=seed)
        base_model = ModelConfig(**{**config.model.__dict__, "seed": seed})

        # ------------------------------------------------------------- full
        with timed(f"ablation: full (seed {seed})"):
            record("full", "complete method", base_data, base_model, seed=seed)

        # ----------------------------------------------- feature-space arms
        without_engineered = [f for f in base_data.features if f not in set(ENGINEERED_FEATURES)]
        with timed(f"ablation: no engineered features (seed {seed})"):
            record(
                "no_engineered",
                "drop the 14 engineered ratio features",
                base_data,
                base_model,
                feature_subset=without_engineered,
                seed=seed,
            )

        without_indicators = [f for f in base_data.features if not f.startswith("isna__")]
        if len(without_indicators) != len(base_data.features):
            with timed(f"ablation: no missing indicators (seed {seed})"):
                record(
                    "no_missing_indicators",
                    "drop explicit missingness indicator columns",
                    base_data,
                    base_model,
                    feature_subset=without_indicators,
                    seed=seed,
                )

        # ------------------------------------------ missing-value handling arm
        with timed(f"ablation: median imputation (seed {seed})"):
            imputed = PreparedData(
                dataset=base_data.dataset,
                splits=base_data.splits.median_imputed()
                if hasattr(base_data.splits, "median_imputed")
                else base_data.splits,
                partition=base_data.partition,
                seed=seed,
            )
            if imputed.splits is base_data.splits:
                # Fall back to the module-level helper when the bundle has no shortcut.
                X_train, X_calib, X_test = median_impute(
                    base_data.splits.X_train,
                    base_data.splits.X_calib,
                    base_data.splits.X_test,
                )
                imputed_splits = replace(
                    base_data.splits,
                    X_train=X_train,
                    X_calib=X_calib,
                    X_test=X_test,
                )
                imputed = PreparedData(
                    dataset=base_data.dataset,
                    splits=imputed_splits,
                    partition=base_data.partition,
                    seed=seed,
                )
            record(
                "median_impute",
                "replace NaN-aware binning with train-median imputation",
                imputed,
                base_model,
                seed=seed,
            )

        # ------------------------------------------------- efficiency arms
        with timed(f"ablation: no feature sampling (seed {seed})"):
            record(
                "no_feature_sampling",
                "use all features at every tree",
                base_data,
                ModelConfig(**{**base_model.__dict__, "feature_fraction": 1.0}),
                seed=seed,
            )

        with timed(f"ablation: no quantization (seed {seed})"):
            record(
                "no_quantization",
                "transmit float64 histograms instead of int16",
                base_data,
                ModelConfig(**{**base_model.__dict__, "quantize_bits": 0}),
                seed=seed,
            )

        with timed(f"ablation: no sibling subtraction (seed {seed})"):
            record(
                "no_sibling_subtraction",
                "build both children's histograms",
                base_data,
                ModelConfig(**{**base_model.__dict__, "sibling_subtraction": False}),
                seed=seed,
            )

        with timed(f"ablation: 8-bit quantization (seed {seed})"):
            record(
                "quantize_8bit",
                "transmit int8 histograms",
                base_data,
                ModelConfig(**{**base_model.__dict__, "quantize_bits": 8}),
                seed=seed,
            )

        # ------------------------------------------------ capacity arms
        for bins in (16, 32, 128):
            if bins == base_model.max_bins:
                continue
            with timed(f"ablation: {bins} bins (seed {seed})"):
                record(
                    f"bins_{bins}",
                    f"histogram resolution of {bins} bins",
                    base_data,
                    ModelConfig(**{**base_model.__dict__, "max_bins": bins}),
                    seed=seed,
                )

        for depth in (4, 6):
            with timed(f"ablation: depth {depth} (seed {seed})"):
                record(
                    f"depth_{depth}",
                    f"depth cap of {depth}",
                    base_data,
                    ModelConfig(**{**base_model.__dict__, "max_depth": depth}),
                    seed=seed,
                )

        with timed(f"ablation: no early stopping (seed {seed})"):
            record(
                "no_early_stopping",
                "train the full round budget",
                base_data,
                ModelConfig(**{**base_model.__dict__, "early_stopping_rounds": 0}),
                seed=seed,
            )

        # ------------------------- evaluation-integrity arm: keep duplicates
        if seed == seeds[0]:
            with timed("ablation: duplicates retained (evaluation integrity)"):
                duplicated = _prepare_variant(config, seed, drop_duplicates=False)
                record(
                    "with_duplicates",
                    "keep duplicate rows and split afterwards (prior-work protocol)",
                    duplicated,
                    base_model,
                    seed=seed,
                )

    # ----------------------------------------------------------- aggregate
    arms: List[str] = []
    for row in rows:
        if row["arm"] not in arms:
            arms.append(str(row["arm"]))

    aggregated: List[Dict[str, object]] = []
    full_accuracy = float(
        np.mean([float(r["accuracy"]) for r in rows if r["arm"] == "full"]) if rows else 0.0
    )
    full_communication = float(
        np.mean([float(r["communication_mb"]) for r in rows if r["arm"] == "full"]) if rows else 0.0
    )

    for arm in arms:
        subset = [r for r in rows if r["arm"] == arm]
        accuracies = [float(r["accuracy"]) for r in subset]
        aggregated.append(
            {
                "arm": arm,
                "description": subset[0]["description"],
                "n_seeds": len(subset),
                "accuracy_mean": float(np.mean(accuracies)),
                "accuracy_std": float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0,
                "delta_vs_full_pp": float(100.0 * (np.mean(accuracies) - full_accuracy)),
                "roc_auc_mean": float(np.mean([float(r["roc_auc"]) for r in subset])),
                "f1_mean": float(np.mean([float(r["f1"]) for r in subset])),
                "communication_mb_mean": float(np.mean([float(r["communication_mb"]) for r in subset])),
                "communication_ratio_vs_full": float(
                    np.mean([float(r["communication_mb"]) for r in subset]) / max(full_communication, 1e-9)
                ),
                "fit_seconds_mean": float(np.mean([float(r["fit_seconds"]) for r in subset])),
                "n_features": subset[0]["n_features"],
            }
        )

    aggregated.sort(key=lambda r: -float(r["accuracy_mean"]))

    duplicate_row = next((r for r in aggregated if r["arm"] == "with_duplicates"), None)
    integrity_note = None
    if duplicate_row is not None:
        integrity_note = {
            "accuracy_with_duplicates": duplicate_row["accuracy_mean"],
            "accuracy_deduplicated": full_accuracy,
            "inflation_pp": float(
                100.0 * (float(duplicate_row["accuracy_mean"]) - full_accuracy)
            ),
            "explanation": (
                "Splitting after deduplication is the only protocol under which a "
                "test row is guaranteed absent from training. The difference here "
                "is the measurable inflation produced by the alternative."
            ),
        }

    payload = {
        "experiment": NAME,
        "rows": rows,
        "aggregated": aggregated,
        "full_accuracy": full_accuracy,
        "evaluation_integrity": integrity_note,
        "seeds": seeds,
    }
    save_json(payload, NAME)
    save_csv(aggregated, "table07_ablation")
    return payload


__all__ = ["NAME", "run"]
