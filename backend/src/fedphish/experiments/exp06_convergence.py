"""Experiment 6: convergence behaviour and communication-efficiency frontier.

Two curves the paper needs
--------------------------
1. **Loss against boosting round.** Reviewers ask for training dynamics because
   they reveal whether a model was trained to convergence or stopped arbitrarily.
   We record training loss, validation loss, validation accuracy and cumulative
   bytes at every round, so the same run answers "did it converge?" and "what did
   convergence cost?".

2. **Accuracy against bytes transmitted.** This is the frontier that justifies the
   communication design. Three knobs move a configuration along it -- per-tree
   feature sampling, histogram quantisation width, and sibling subtraction -- and
   each is swept here. Plotting accuracy against cumulative megabytes rather than
   against rounds is deliberate: rounds are free to a reader, bytes are not.

The comparison point is the prior protocol, which transmits complete boosters. Its
cost is a single large transfer per round, and it appears on the same axes so the
difference is read off directly rather than argued.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from fedphish.config import ModelConfig, PrivacyConfig, RunConfig
from fedphish.eval.metrics import evaluate
from fedphish.experiments.common import prepare, train_federated
from fedphish.fed.ensemble_baseline import EnsembleAveragingFL
from fedphish.fed.histogram import theoretical_histogram_bytes
from fedphish.utils.io import save_csv, save_json
from fedphish.utils.logging_utils import banner, get_logger, timed

LOGGER = get_logger()
NAME = "exp06_convergence"


def run(config: RunConfig) -> Dict[str, object]:
    banner("Experiment 6: convergence and communication efficiency")
    seed = int(config.experiment.seeds[0])
    data = prepare(config, seed=seed)

    # ------------------------------------------------------- reference curve
    model_config = ModelConfig(**{**config.model.__dict__, "seed": seed})
    model_config.early_stopping_rounds = 0  # show the whole trajectory
    with timed("convergence trace"):
        model, scores = train_federated(data, model_config, PrivacyConfig(enabled=False))

    history = list(model.history)
    for record in history:
        record["cumulative_mb"] = float(record["cumulative_bytes"]) / (1024.0 * 1024.0)

    # Test accuracy at intervals along the trajectory, computed once by replaying
    # the ensemble rather than retraining.
    staged: List[Dict[str, float]] = []
    stride = max(1, len(model.trees) // 40)
    raw = np.full(data.splits.y_test.size, model.base_score, dtype=np.float64)
    codes = model.mapper.transform(data.splits.X_test)
    for index, tree in enumerate(model.trees, start=1):
        raw += tree.predict(codes, model.mapper.missing_bin_)
        if index % stride == 0 or index == len(model.trees):
            probability = 1.0 / (1.0 + np.exp(-raw))
            metrics = evaluate(data.splits.y_test, probability)
            cumulative = history[index - 1]["cumulative_mb"] if index <= len(history) else float("nan")
            staged.append(
                {
                    "round": index,
                    "test_accuracy": metrics["accuracy"],
                    "test_roc_auc": metrics["roc_auc"],
                    "test_f1": metrics["f1"],
                    "cumulative_mb": float(cumulative),
                }
            )

    # ------------------------------------------- communication frontier sweep
    frontier: List[Dict[str, object]] = []
    for fraction in config.experiment.feature_fractions:
        for bits in config.experiment.quantize_bit_grid:
            for subtraction in (True, False) if fraction == 0.5 else (True,):
                variant = ModelConfig(
                    **{
                        **config.model.__dict__,
                        "seed": seed,
                        "feature_fraction": float(fraction),
                        "quantize_bits": int(bits),
                        "sibling_subtraction": bool(subtraction),
                    }
                )
                label = f"ff={fraction:g}, bits={bits or 64}, sub={'on' if subtraction else 'off'}"
                with timed(f"frontier point {label}"):
                    variant_model, variant_scores = train_federated(
                        data, variant, PrivacyConfig(enabled=False)
                    )
                metrics = evaluate(data.splits.y_test, variant_scores["test"])
                ledger = variant_model.ledger.report()
                frontier.append(
                    {
                        "label": label,
                        "feature_fraction": float(fraction),
                        "quantize_bits": int(bits),
                        "sibling_subtraction": bool(subtraction),
                        "accuracy": metrics["accuracy"],
                        "roc_auc": metrics["roc_auc"],
                        "f1": metrics["f1"],
                        "total_mb": ledger["total_mb"],
                        "uplink_mb": float(ledger["uplink_bytes"]) / (1024.0 * 1024.0),
                        "downlink_mb": float(ledger["downlink_bytes"]) / (1024.0 * 1024.0),
                        "n_histogram_releases": ledger["n_histogram_releases"],
                        "n_trees": len(variant_model.trees),
                        "protocol": "FedHistGBDT (ours)",
                    }
                )
                LOGGER.info(
                    "%-34s accuracy %.4f | %.2f MB", label, metrics["accuracy"], ledger["total_mb"]
                )

    # ------------------------------------------------ prior protocol on the axes
    with timed("prior protocol communication cost"):
        prior = EnsembleAveragingFL(
            model_config=ModelConfig(**{**config.model.__dict__, "seed": seed}), n_rounds=1
        )
        prior.fit(
            data.splits.X_train,
            data.splits.y_train,
            data.client_indices,
            feature_names=data.features,
        )
    prior_metrics = evaluate(data.splits.y_test, prior.predict_proba(data.splits.X_test))
    prior_ledger = prior.ledger.report()
    frontier.append(
        {
            "label": "model-averaging (prior work)",
            "feature_fraction": 1.0,
            "quantize_bits": 0,
            "sibling_subtraction": False,
            "accuracy": prior_metrics["accuracy"],
            "roc_auc": prior_metrics["roc_auc"],
            "f1": prior_metrics["f1"],
            "total_mb": prior_ledger["total_mb"],
            "uplink_mb": float(prior_ledger["uplink_bytes"]) / (1024.0 * 1024.0),
            "downlink_mb": float(prior_ledger["downlink_bytes"]) / (1024.0 * 1024.0),
            "n_histogram_releases": 0,
            "n_trees": int(sum(len(m.trees) for m in prior.client_models)),
            "protocol": "Model-averaging FL",
        }
    )

    # ------------------------------------------------------- Pareto extraction
    ours = [f for f in frontier if f["protocol"] == "FedHistGBDT (ours)"]
    pareto: List[Dict[str, object]] = []
    for candidate in sorted(ours, key=lambda r: float(r["total_mb"])):
        if all(float(candidate["accuracy"]) > float(p["accuracy"]) for p in pareto):
            pareto.append(candidate)

    best_accuracy = max((float(f["accuracy"]) for f in ours), default=0.0)
    cheapest_within_half_point = min(
        (f for f in ours if float(f["accuracy"]) >= best_accuracy - 0.005),
        key=lambda r: float(r["total_mb"]),
        default=None,
    )

    savings = None
    if cheapest_within_half_point is not None and prior_ledger["total_mb"] > 0:
        savings = {
            "our_mb": cheapest_within_half_point["total_mb"],
            "prior_mb": prior_ledger["total_mb"],
            "reduction_factor": float(
                prior_ledger["total_mb"] / max(float(cheapest_within_half_point["total_mb"]), 1e-9)
            ),
            "our_accuracy": cheapest_within_half_point["accuracy"],
            "prior_accuracy": prior_metrics["accuracy"],
            "configuration": cheapest_within_half_point["label"],
        }

    theoretical = {
        "per_node_bytes_naive": theoretical_histogram_bytes(
            len(data.features), config.model.max_bins, 0, 1, 1
        ),
        "per_node_bytes_configured": theoretical_histogram_bytes(
            int(round(config.model.feature_fraction * len(data.features))),
            config.model.max_bins,
            config.model.quantize_bits,
            1,
            1,
        ),
        "n_features": len(data.features),
        "max_bins": config.model.max_bins,
        "note": (
            "Per-node cost is independent of dataset size: it depends only on the "
            "number of sampled features and the histogram resolution."
        ),
    }

    payload = {
        "experiment": NAME,
        "seed": seed,
        "history": history,
        "staged_test_metrics": staged,
        "communication_frontier": frontier,
        "pareto_points": pareto,
        "communication_savings": savings,
        "theoretical_cost": theoretical,
        "converged": bool(
            len(history) > 5
            and abs(float(history[-1]["train_logloss"]) - float(history[-5]["train_logloss"])) < 1e-3
        ),
    }
    save_json(payload, NAME)
    save_csv(frontier, "table08_communication_frontier")
    save_csv(staged, "table08b_convergence_trace")
    return payload


__all__ = ["NAME", "run"]
