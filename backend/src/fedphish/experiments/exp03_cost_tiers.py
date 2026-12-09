"""Experiment 3: the accuracy/latency Pareto frontier over feature cost tiers.

The deployment problem this addresses
-------------------------------------
The features that dominate importance rankings on this dataset -- autonomous
system number, HTTP response time, DNS time-to-live, WHOIS activation and
expiry dates -- cannot be obtained inside a browser at click time. Each requires
a network round trip to an external service. A model that depends on them cannot
run as an inline warning; it can only run after the page has already loaded, or
server-side.

The prior system never separated these costs, then shipped a browser extension
that posted twelve lexical fields to a model trained on all of them. The missing
features were silently filled with zeros, which put every query far outside the
training distribution and produced a constant "phishing" verdict: the measured
probability for ``https://google.com`` was 0.9998, identical to that of a crafted
attack URL. A model can be accurate offline and still be useless online, and
nothing in an accuracy table reveals it.

What is measured
----------------
Three nested feature budgets, trained and evaluated independently:

``T0``  lexical only, computable from the URL string with no network access
``T1``  T0 plus DNS and TLS attributes, one resolver round trip
``T2``  T1 plus WHOIS and HTTP attributes, several external round trips

For each budget we report accuracy, ROC-AUC, recall at a fixed false-positive
budget, the feature-acquisition latency implied by the tier, and model inference
time. The result is a Pareto frontier that lets a deployer choose a point rather
than inherit one, and it tells the reader exactly what the accuracy at the top of
the main table costs in milliseconds.

The T0 model is the one the dashboard ships, because it is the only one that can
honestly score a pasted URL.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from fedphish.config import ModelConfig, PrivacyConfig, RunConfig
from fedphish.data.feature_tiers import (
    TIER_DEPLOYABLE_IN_BROWSER,
    TIER_LABELS,
    TIER_LATENCY_MS,
    TIER_LATENCY_PROVENANCE,
    budget_latency_ms,
    columns_within_budget,
    tier_counts,
    tier_map,
)
from fedphish.eval.conformal import calibrate, evaluate_policy
from fedphish.eval.metrics import evaluate, tpr_at_fpr
from fedphish.experiments.common import (
    inference_latency_microseconds,
    prepare,
    train_federated,
)
from fedphish.paths import DASHBOARD_BUNDLE_DIR, MODEL_DIR
from fedphish.utils.io import save_csv, save_json
from fedphish.utils.logging_utils import banner, get_logger, timed

LOGGER = get_logger()
NAME = "exp03_cost_tiers"


def run(config: RunConfig) -> Dict[str, object]:
    banner("Experiment 3: feature cost tiers")
    seeds = list(config.experiment.seeds)[: max(1, min(3, len(config.experiment.seeds)))]

    rows: List[Dict[str, object]] = []
    tier_models: Dict[int, object] = {}
    per_tier_scores: Dict[int, Dict[str, np.ndarray]] = {}

    reference_data = prepare(config, seed=seeds[0])
    assignment = tier_map(reference_data.features)
    counts = tier_counts(reference_data.features)

    for tier in (0, 1, 2):
        subset = columns_within_budget(reference_data.features, tier)
        if not subset:
            LOGGER.warning("tier %d has no features; skipping", tier)
            continue

        tier_accuracies: List[float] = []
        tier_aucs: List[float] = []
        tier_recalls: List[float] = []

        for seed in seeds:
            data = prepare(config, seed=seed)
            model_config = ModelConfig(**config.model.__dict__)
            model_config.seed = seed
            with timed(f"tier {tier} (seed {seed}, {len(subset)} features)"):
                model, scores = train_federated(
                    data,
                    model_config,
                    PrivacyConfig(enabled=False),
                    feature_subset=subset,
                )
            metrics = evaluate(data.splits.y_test, scores["test"])
            tier_accuracies.append(metrics["accuracy"])
            tier_aucs.append(metrics["roc_auc"])
            tier_recalls.append(metrics["tpr_at_fpr_0.01"])

            if seed == seeds[0]:
                tier_models[tier] = model
                per_tier_scores[tier] = scores

        model = tier_models[tier]
        scores = per_tier_scores[tier]
        data = prepare(config, seed=seeds[0])
        subset_splits = data.splits.subset_features(subset)

        policy = calibrate(
            scores["calib"],
            data.splits.y_calib,
            config.conformal.target_fpr,
            config.conformal.target_fnr,
        )
        policy_result = evaluate_policy(policy, scores["test"], data.splits.y_test)
        metrics = evaluate(data.splits.y_test, scores["test"])
        operating = tpr_at_fpr(data.splits.y_test, scores["test"], config.conformal.target_fpr)

        acquisition_ms = budget_latency_ms(tier)
        inference_us = inference_latency_microseconds(model, subset_splits.X_test)

        row: Dict[str, object] = {
            "tier": tier,
            "tier_label": TIER_LABELS[tier],
            "n_features": len(subset),
            "accuracy_mean": float(np.mean(tier_accuracies)),
            "accuracy_std": float(np.std(tier_accuracies, ddof=1)) if len(tier_accuracies) > 1 else 0.0,
            "roc_auc_mean": float(np.mean(tier_aucs)),
            "recall_at_1pct_fpr_mean": float(np.mean(tier_recalls)),
            "feature_acquisition_ms": acquisition_ms,
            "latency_provenance": TIER_LATENCY_PROVENANCE[tier],
            "inference_us_per_url": inference_us,
            "total_latency_ms": float(acquisition_ms + inference_us / 1000.0),
            "deployable_in_browser": TIER_DEPLOYABLE_IN_BROWSER[tier],
            "conformal_achieved_fpr": policy_result["achieved_fpr"],
            "conformal_block_recall": policy_result["block_recall"],
            "model_size_kb": model.model_size_bytes() / 1024.0,
        }
        row.update({k: v for k, v in metrics.items() if k in ("precision", "recall", "f1", "fpr", "average_precision", "ece")})
        rows.append(row)

        LOGGER.info(
            "tier %d (%s): %d features, accuracy %.4f, acquisition %.2f ms, browser-deployable %s",
            tier,
            TIER_LABELS[tier],
            len(subset),
            row["accuracy_mean"],
            acquisition_ms,
            row["deployable_in_browser"],
        )

    # ------------------------------------------------------ efficiency framing
    frontier: List[Dict[str, object]] = []
    if rows:
        best = max(rows, key=lambda r: float(r["accuracy_mean"]))
        for row in rows:
            accuracy_cost = float(best["accuracy_mean"]) - float(row["accuracy_mean"])
            speedup = (
                float(best["total_latency_ms"]) / max(float(row["total_latency_ms"]), 1e-6)
            )
            frontier.append(
                {
                    "tier": row["tier"],
                    "tier_label": row["tier_label"],
                    "accuracy": row["accuracy_mean"],
                    "accuracy_points_below_best": float(100.0 * accuracy_cost),
                    "latency_ms": row["total_latency_ms"],
                    "speedup_vs_best": float(speedup),
                    "accuracy_points_per_ms_saved": float(
                        100.0 * accuracy_cost
                        / max(float(best["total_latency_ms"]) - float(row["total_latency_ms"]), 1e-6)
                    )
                    if row["tier"] != best["tier"]
                    else 0.0,
                    "deployable_in_browser": row["deployable_in_browser"],
                }
            )

    # ------------------------------- persist the tier-0 model for the dashboard
    dashboard_note = "tier 0 model unavailable"
    if 0 in tier_models:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        DASHBOARD_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
        tier0_subset = columns_within_budget(reference_data.features, 0)
        data = prepare(config, seed=seeds[0])
        scores = per_tier_scores[0]
        policy = calibrate(
            scores["calib"],
            data.splits.y_calib,
            config.conformal.target_fpr,
            config.conformal.target_fnr,
        )

        tier_models[0].save(MODEL_DIR / "tier0_url_model.json")
        tier_models[0].save(DASHBOARD_BUNDLE_DIR / "tier0_url_model.json")
        bundle = {
            "model_file": "tier0_url_model.json",
            "tier": 0,
            "tier_label": TIER_LABELS[0],
            "features": tier0_subset,
            "n_features": len(tier0_subset),
            "conformal_policy": policy.to_dict(),
            "test_metrics": evaluate(data.splits.y_test, scores["test"]),
            "note": (
                "This model uses only URL-string features, so a pasted URL can be "
                "scored with no network calls and no missing-value imputation."
            ),
        }
        save_json(bundle, "tier0_bundle", directory=DASHBOARD_BUNDLE_DIR)
        dashboard_note = f"tier 0 model saved with {len(tier0_subset)} features"

    # ------------------- full model persisted too, for the performance tab
    if 2 in tier_models:
        tier_models[2].save(MODEL_DIR / "full_model.json")

    payload = {
        "experiment": NAME,
        "tiers": rows,
        "pareto_frontier": frontier,
        "tier_feature_counts": counts,
        "tier_latency_ms": TIER_LATENCY_MS,
        "latency_provenance": TIER_LATENCY_PROVENANCE,
        "feature_tier_assignment": assignment,
        "dashboard": dashboard_note,
        "seeds": seeds,
        "interpretation": (
            "Tier 0 runs entirely in the browser. Each higher tier buys accuracy "
            "with a network round trip, and the frontier quantifies the exchange "
            "rate so a deployment can choose a point deliberately."
        ),
    }
    save_json(payload, NAME)
    save_csv(rows, "table05_cost_tiers")
    save_csv(frontier, "table05b_pareto_frontier")
    return payload


__all__ = ["NAME", "run"]
