"""Experiment 1: main comparison against baselines, with significance testing.

What this produces
------------------
The paper's headline table. For every model:

* test metrics at the 0.5 threshold and at controlled false-positive budgets
* the train/test accuracy gap, so overfitting is visible rather than hidden
* mean and standard deviation across independent seeds
* bootstrap confidence intervals on accuracy and ROC-AUC
* McNemar tests of our method against every baseline, Holm-corrected

Methodological commitments
--------------------------
* Every model sees the identical train/calibration/test partition.
* Duplicate rows are removed *before* splitting, so no test row also appears in
  training. On this dataset that is 1,240 rows; leaving them in inflates every
  reported number.
* The federated model is compared not only against centralized learners but
  against the two baselines that actually threaten the contribution: the best
  single client training alone, and the prior model-averaging protocol. If
  federation did not help, this table would say so.
* Leave-one-client-out results are reported alongside the random split, because
  cross-silo transfer is the setting a deployed federated filter faces.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from fedphish.baselines.zoo import (
    build_numpy_baselines,
    fit_and_time,
    optional_library_baselines,
)
from fedphish.config import ModelConfig, PrivacyConfig, RunConfig
from fedphish.eval.conformal import calibrate, evaluate_policy, sweep
from fedphish.eval.metrics import average_precision, evaluate, roc_auc, roc_curve
from fedphish.eval.metrics import precision_recall_curve
from fedphish.eval.stats import (
    aggregate_seeds,
    bootstrap_ci,
    holm_bonferroni,
    mcnemar,
    paired_bootstrap_difference,
)
from fedphish.experiments.common import (
    PreparedData,
    federated_centralized_parity,
    inference_latency_microseconds,
    leave_one_client_out,
    metrics_row,
    prepare,
    train_federated,
)
from fedphish.fed.ensemble_baseline import EnsembleAveragingFL, local_only_models
from fedphish.utils.io import save_csv, save_json
from fedphish.utils.logging_utils import banner, get_logger, timed

LOGGER = get_logger()
NAME = "exp01_main"
OURS = "FedHistGBDT (ours)"


def _run_one_seed(config: RunConfig, seed: int) -> Dict[str, object]:
    """All models for one seed. Returns rows plus retained test scores."""
    data = prepare(config, seed=seed)
    model_config = ModelConfig(**config.model.__dict__)
    model_config.seed = seed

    rows: List[Dict[str, object]] = []
    test_scores: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ ours
    with timed(f"{OURS} (seed {seed})"):
        model, scores = train_federated(
            data, model_config, PrivacyConfig(enabled=False), verbose_every=50
        )
    report = model.report()
    rows.append(
        metrics_row(
            OURS,
            data,
            scores,
            extra={
                "family": "federated",
                "n_trees": report["n_trees"],
                "fit_seconds": report["fit_seconds"],
                "communication_mb": report["communication"]["total_mb"],
                "model_size_kb": report["model_size_bytes"] / 1024.0,
                "inference_us_per_row": inference_latency_microseconds(
                    model, data.splits.X_test
                ),
                "n_clients": data.partition.n_clients,
            },
        )
    )
    test_scores[OURS] = scores["test"]
    convergence_history = model.history
    importance = model.top_features(k=25, kind="gain")

    # ------------------------------------------ centralized, same engine, K=1
    centralized_config = ModelConfig(**model_config.__dict__)
    with timed(f"centralized histogram GBDT (seed {seed})"):
        centralized, centralized_scores = train_federated(
            data,
            centralized_config,
            PrivacyConfig(enabled=False),
            client_indices=[np.arange(data.splits.y_train.size, dtype=np.int64)],
        )
    rows.append(
        metrics_row(
            "Centralized HistGBDT (upper reference)",
            data,
            centralized_scores,
            extra={
                "family": "centralized",
                "n_trees": len(centralized.trees),
                "fit_seconds": centralized.fit_seconds_,
                "communication_mb": 0.0,
                "model_size_kb": centralized.model_size_bytes() / 1024.0,
                "n_clients": 1,
            },
        )
    )
    test_scores["Centralized HistGBDT (upper reference)"] = centralized_scores["test"]

    # ------------------------------------- prior work: model-averaging ensemble
    with timed(f"ensemble-averaging baseline (seed {seed})"):
        prior_config = ModelConfig(**model_config.__dict__)
        prior = EnsembleAveragingFL(model_config=prior_config, n_rounds=2)
        prior.fit(
            data.splits.X_train,
            data.splits.y_train,
            data.client_indices,
            feature_names=data.features,
            X_probe=data.splits.X_test[:2000],
        )
    prior_scores = {
        "train": prior.predict_proba(data.splits.X_train),
        "calib": prior.predict_proba(data.splits.X_calib),
        "test": prior.predict_proba(data.splits.X_test),
    }
    prior_report = prior.report()
    rows.append(
        metrics_row(
            "Model-averaging FL (prior work)",
            data,
            prior_scores,
            extra={
                "family": "federated",
                "n_trees": prior_report["total_trees"],
                "fit_seconds": prior_report["fit_seconds"],
                "communication_mb": prior_report["communication"]["total_mb"],
                "model_size_kb": prior_report["model_size_bytes"] / 1024.0,
                "n_clients": prior_report["n_clients"],
            },
        )
    )
    test_scores["Model-averaging FL (prior work)"] = prior_scores["test"]

    # ------------------------------- local-only: does collaboration help at all?
    with timed(f"local-only client models (seed {seed})"):
        locals_ = local_only_models(
            data.splits.X_train,
            data.splits.y_train,
            data.client_indices,
            model_config,
            feature_names=data.features,
        )
    local_rows = []
    best_local_accuracy = -1.0
    best_local_scores: Optional[np.ndarray] = None
    for client_id, local_model in enumerate(locals_):
        local_probability = local_model.predict_proba(data.splits.X_test)
        local_metrics = evaluate(data.splits.y_test, local_probability)
        local_metrics.update({"client": client_id, "n_local_rows": int(data.client_indices[client_id].size)})
        local_rows.append(local_metrics)
        if local_metrics["accuracy"] > best_local_accuracy:
            best_local_accuracy = float(local_metrics["accuracy"])
            best_local_scores = local_probability
    if best_local_scores is not None:
        rows.append(
            metrics_row(
                "Best single client (no collaboration)",
                data,
                {
                    "train": np.zeros(data.splits.y_train.size),
                    "test": best_local_scores,
                    "calib": np.zeros(data.splits.y_calib.size),
                },
                extra={"family": "local", "communication_mb": 0.0, "n_clients": 1},
            )
        )
        rows[-1]["train_accuracy"] = float("nan")
        rows[-1]["generalization_gap"] = float("nan")
        test_scores["Best single client (no collaboration)"] = best_local_scores

    # ----------------------------------------------------- classical baselines
    baselines = build_numpy_baselines(seed=seed, fast=config.runtime.profile == "fast")
    if not config.runtime.skip_optional_baselines:
        baselines += optional_library_baselines(seed=seed)

    for key, baseline in baselines:
        label = getattr(baseline, "name", key)
        try:
            with timed(f"{label} (seed {seed})"):
                fitted = fit_and_time(baseline, data.splits.X_train, data.splits.y_train)
            baseline_scores = {
                "train": baseline.predict_proba(data.splits.X_train),  # type: ignore[attr-defined]
                "calib": baseline.predict_proba(data.splits.X_calib),  # type: ignore[attr-defined]
                "test": baseline.predict_proba(data.splits.X_test),  # type: ignore[attr-defined]
            }
            rows.append(
                metrics_row(
                    label,
                    data,
                    baseline_scores,
                    extra={
                        "family": "centralized",
                        "fit_seconds": fitted["fit_seconds"],
                        "communication_mb": 0.0,
                        "n_clients": 1,
                    },
                )
            )
            test_scores[label] = baseline_scores["test"]
        except Exception as error:  # a failing optional baseline must not stop the run
            LOGGER.warning("baseline %s failed: %s", label, error)

    return {
        "seed": seed,
        "rows": rows,
        "test_scores": test_scores,
        "local_client_rows": local_rows,
        "convergence": convergence_history,
        "importance": importance,
        "prior_round_idempotence": prior_report["round_idempotence"],
        "our_report": report,
    }


def run(config: RunConfig) -> Dict[str, object]:
    """Execute experiment 1 across all configured seeds."""
    banner("Experiment 1: main comparison")
    seeds = list(config.experiment.seeds)
    per_seed: List[Dict[str, object]] = []

    for seed in seeds:
        LOGGER.info("--- seed %d of %s ---", seed, seeds)
        per_seed.append(_run_one_seed(config, seed))

    # --------------------------------------------------- aggregate across seeds
    model_names: List[str] = []
    for entry in per_seed:
        for row in entry["rows"]:
            if row["model"] not in model_names:
                model_names.append(str(row["model"]))

    aggregated: List[Dict[str, object]] = []
    metric_keys = (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "mcc",
        "fpr",
        "ece",
        "brier",
        "tpr_at_fpr_0.01",
        "generalization_gap",
        "fit_seconds",
        "communication_mb",
    )
    for name in model_names:
        row: Dict[str, object] = {"model": name, "n_seeds": 0}
        collected = [r for entry in per_seed for r in entry["rows"] if r["model"] == name]
        row["n_seeds"] = len(collected)
        row["family"] = collected[0].get("family", "") if collected else ""
        for key in metric_keys:
            values = [float(r[key]) for r in collected if key in r and r[key] is not None]
            stats = aggregate_seeds(values)
            row[f"{key}_mean"] = stats["mean"]
            row[f"{key}_std"] = stats["std"]
        aggregated.append(row)
    aggregated.sort(key=lambda r: -(r.get("accuracy_mean") or 0.0))

    # ------------------------------------------- significance on the first seed
    reference = per_seed[0]
    y_test = prepare(config, seed=int(reference["seed"])).splits.y_test
    our_scores = reference["test_scores"][OURS]

    comparisons: List[Dict[str, object]] = []
    raw_p_values: List[float] = []
    for name, scores in reference["test_scores"].items():
        if name == OURS:
            continue
        test = mcnemar(y_test, (our_scores >= 0.5).astype(np.int8), (scores >= 0.5).astype(np.int8))
        auc_difference = paired_bootstrap_difference(
            y_test,
            our_scores,
            scores,
            roc_auc,
            n_iterations=min(config.experiment.bootstrap_iters, 1000),
            seed=0,
        )
        comparisons.append(
            {
                "baseline": name,
                "our_accuracy": float(np.mean((our_scores >= 0.5) == y_test)),
                "baseline_accuracy": float(np.mean((scores >= 0.5) == y_test)),
                "accuracy_delta": float(
                    np.mean((our_scores >= 0.5) == y_test) - np.mean((scores >= 0.5) == y_test)
                ),
                "mcnemar_statistic": test["statistic"],
                "mcnemar_p": test["p_value"],
                "mcnemar_test": test["test"],
                "discordant_pairs": test["discordant"],
                "auc_delta": auc_difference["difference"],
                "auc_delta_ci_low": auc_difference["lower"],
                "auc_delta_ci_high": auc_difference["upper"],
            }
        )
        raw_p_values.append(float(test["p_value"]))

    corrected = holm_bonferroni(raw_p_values)
    for comparison, adjustment in zip(comparisons, corrected):
        comparison["mcnemar_p_holm"] = adjustment["p_adjusted"]
        comparison["significant_at_0.05"] = adjustment["significant"]

    # ------------------------------------------------ confidence intervals, ours
    intervals = {
        "accuracy": bootstrap_ci(
            y_test,
            our_scores,
            lambda y, s: float(np.mean((s >= 0.5) == y)),
            n_iterations=config.experiment.bootstrap_iters,
        ),
        "roc_auc": bootstrap_ci(
            y_test, our_scores, roc_auc, n_iterations=config.experiment.bootstrap_iters
        ),
        "average_precision": bootstrap_ci(
            y_test, our_scores, average_precision, n_iterations=config.experiment.bootstrap_iters
        ),
    }

    # ------------------------------------------------------- conformal operating
    data = prepare(config, seed=int(reference["seed"]))
    calibration_scores = None
    for entry_row in reference["rows"]:
        if entry_row["model"] == OURS:
            break
    model, scores = train_federated(
        data,
        ModelConfig(**{**config.model.__dict__, "seed": int(reference["seed"])}),
        PrivacyConfig(enabled=False),
    )
    policy = calibrate(
        scores["calib"],
        data.splits.y_calib,
        config.conformal.target_fpr,
        config.conformal.target_fnr,
    )
    conformal_rows = sweep(
        scores["calib"],
        data.splits.y_calib,
        scores["test"],
        data.splits.y_test,
        config.conformal.sweep,
        beta=config.conformal.target_fnr,
    )
    policy_evaluation = evaluate_policy(policy, scores["test"], data.splits.y_test)

    # ------------------------------------------------------------ curve payloads
    fpr, tpr, _ = roc_curve(y_test, our_scores)
    precision, recall, _ = precision_recall_curve(y_test, our_scores)
    stride = max(1, fpr.size // 400)

    parity = federated_centralized_parity(data, ModelConfig(**config.model.__dict__))
    loco = leave_one_client_out(data, ModelConfig(**config.model.__dict__))

    payload: Dict[str, object] = {
        "experiment": NAME,
        "seeds": seeds,
        "per_seed_rows": [r for entry in per_seed for r in entry["rows"]],
        "aggregated": aggregated,
        "comparisons": comparisons,
        "confidence_intervals": intervals,
        "local_client_rows": reference["local_client_rows"],
        "convergence": reference["convergence"],
        "feature_importance": reference["importance"],
        "conformal_policy": policy.to_dict(),
        "conformal_evaluation": policy_evaluation,
        "conformal_sweep": conformal_rows,
        "federated_centralized_parity": parity,
        "leave_one_client_out": loco,
        "prior_round_idempotence": reference["prior_round_idempotence"],
        "our_report": reference["our_report"],
        "data_summary": data.summary(),
        "roc_curve": {
            "fpr": fpr[::stride].tolist(),
            "tpr": tpr[::stride].tolist(),
        },
        "pr_curve": {
            "precision": precision[:: max(1, precision.size // 400)].tolist(),
            "recall": recall[:: max(1, recall.size // 400)].tolist(),
        },
        "confusion_matrices": {
            name: list(
                map(
                    int,
                    (
                        np.count_nonzero((y_test == 0) & (s < 0.5)),
                        np.count_nonzero((y_test == 0) & (s >= 0.5)),
                        np.count_nonzero((y_test == 1) & (s < 0.5)),
                        np.count_nonzero((y_test == 1) & (s >= 0.5)),
                    ),
                )
            )
            for name, s in reference["test_scores"].items()
        },
    }

    save_json(payload, NAME)
    save_csv(aggregated, "table03_main_comparison")
    save_csv(comparisons, "table03b_significance")
    save_csv(conformal_rows, "table10_conformal_operating")
    save_csv(loco, "table03c_leave_one_client_out")

    LOGGER.info(
        "experiment 1 complete: best accuracy %.4f (%s), parity holds: %s",
        aggregated[0].get("accuracy_mean", float("nan")),
        aggregated[0]["model"],
        parity["parity_holds"],
    )
    return payload


__all__ = ["NAME", "OURS", "run"]
