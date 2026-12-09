"""Experiment 4: the privacy/utility exchange, measured rather than asserted.

Two questions, both answered empirically
----------------------------------------
1. **What does formal privacy cost in accuracy?** We sweep the Gaussian noise
   multiplier, compute the resulting epsilon from the Renyi accountant at the
   run's actual number of histogram releases, and plot accuracy against epsilon.
   The curve is the paper's privacy/utility frontier.

2. **Does the protocol actually leak less than the one it replaces?** We run a
   loss-based membership-inference attack against three protocols trained on the
   same data: model-averaging as in prior work, our protocol without noise, and
   our protocol with noise. Attack AUC near 0.5 means no measurable leakage.

Why the second question matters more than the first
---------------------------------------------------
The prior work asserted privacy preservation because raw rows stayed local, while
shipping every client's fully trained booster to every other participant. Local
models fitted to small shards memorise those shards, so their confidence patterns
disclose membership. That is a claim which can be tested, and a claim that is
tested is worth more in review than one that is repeated.

The accounting is honest about its own assumptions, which are stated in the
results payload rather than buried: the guarantee is example-level, applies to a
single training run, presumes an honest-but-curious server with secure
aggregation, and covers the histogram releases that the accountant counted.
Growth is constrained by hessian mass and never by raw node row counts, so no
unaccounted count statistic is released.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from fedphish.config import ModelConfig, PrivacyConfig, RunConfig
from fedphish.eval.attacks import compare_protocols, node_count_exposure
from fedphish.eval.metrics import evaluate
from fedphish.experiments.common import prepare, train_federated
from fedphish.fed.dp import epsilon_for_releases
from fedphish.fed.ensemble_baseline import EnsembleAveragingFL
from fedphish.utils.io import save_csv, save_json
from fedphish.utils.logging_utils import banner, get_logger, timed

LOGGER = get_logger()
NAME = "exp04_privacy"


def run(config: RunConfig) -> Dict[str, object]:
    banner("Experiment 4: privacy and utility")
    seed = int(config.experiment.seeds[0])
    data = prepare(config, seed=seed)

    rows: List[Dict[str, object]] = []
    attack_inputs: Dict[str, Dict[str, np.ndarray]] = {}

    # Members are training rows; non-members are test rows never seen in training.
    member_labels = data.splits.y_train
    nonmember_labels = data.splits.y_test

    # ------------------------------------------------------ noise multiplier sweep
    # Always defined, so a missing zero-noise arm shows up as absent rather
    # than as a convincing empty result.
    no_noise_exposure = {}

    for noise in config.experiment.dp_noise_multipliers:
        model_config = ModelConfig(**config.model.__dict__)
        model_config.seed = seed
        privacy_config = PrivacyConfig(**config.privacy.__dict__)
        privacy_config.enabled = float(noise) > 0.0
        privacy_config.noise_multiplier = float(noise)

        with timed(f"DP noise multiplier z={noise}"):
            model, scores = train_federated(data, model_config, privacy_config)

        metrics = evaluate(data.splits.y_test, scores["test"])
        privacy_report = model.privatizer.report()
        n_releases = int(model.ledger.n_histogram_releases)

        if float(noise) > 0.0:
            # epsilon_for_releases returns a float, not a report dict. The
            # accountant object is what carries the richer breakdown; this
            # helper is the scalar convenience wrapper around it.
            epsilon = float(
                epsilon_for_releases(float(noise), n_releases, config.privacy.delta)
            )
        else:
            epsilon = float("inf")

        row: Dict[str, object] = {
            "noise_multiplier": float(noise),
            "epsilon": epsilon,
            "delta": config.privacy.delta,
            "n_histogram_releases": n_releases,
            "dp_enabled": bool(privacy_config.enabled),
            "n_trees": len(model.trees),
            "communication_mb": model.ledger.report()["total_mb"],
        }
        row.update(metrics)
        rows.append(row)

        LOGGER.info(
            "z=%-5.2f | epsilon=%s | accuracy %.4f | AUC %.4f",
            noise,
            "inf" if not np.isfinite(epsilon) else f"{epsilon:.2f}",
            metrics["accuracy"],
            metrics["roc_auc"],
        )

        # Retain two points for the membership-inference comparison.
        if float(noise) == 0.0:
            attack_inputs["FedHistGBDT (no noise)"] = {
                "member_labels": member_labels,
                "member_probability": scores["train"],
                "nonmember_labels": nonmember_labels,
                "nonmember_probability": scores["test"],
            }
            baseline_accuracy = float(metrics["accuracy"])
            no_noise_exposure = node_count_exposure(model.trees)
        elif "FedHistGBDT (DP)" not in attack_inputs and float(noise) >= 1.0:
            attack_inputs[f"FedHistGBDT (DP, z={noise:g})"] = {
                "member_labels": member_labels,
                "member_probability": scores["train"],
                "nonmember_labels": nonmember_labels,
                "nonmember_probability": scores["test"],
            }

    # -------------------------------------- prior protocol, for the attack panel
    with timed("model-averaging baseline for membership inference"):
        prior = EnsembleAveragingFL(
            model_config=ModelConfig(**{**config.model.__dict__, "seed": seed}), n_rounds=1
        )
        prior.fit(
            data.splits.X_train,
            data.splits.y_train,
            data.client_indices,
            feature_names=data.features,
        )
    attack_inputs["Model-averaging FL (prior work)"] = {
        "member_labels": member_labels,
        "member_probability": prior.predict_proba(data.splits.X_train),
        "nonmember_labels": nonmember_labels,
        "nonmember_probability": prior.predict_proba(data.splits.X_test),
    }

    attack_rows = compare_protocols(attack_inputs)

    # --------------------------------------------------------------- utility cost
    utility_cost: List[Dict[str, object]] = []
    finite = [r for r in rows if np.isfinite(float(r["epsilon"]))]
    reference = next((r for r in rows if float(r["noise_multiplier"]) == 0.0), None)
    if reference is not None:
        for row in finite:
            utility_cost.append(
                {
                    "epsilon": row["epsilon"],
                    "noise_multiplier": row["noise_multiplier"],
                    "accuracy": row["accuracy"],
                    "accuracy_points_lost": float(
                        100.0 * (float(reference["accuracy"]) - float(row["accuracy"]))
                    ),
                    "roc_auc": row["roc_auc"],
                    "auc_lost": float(float(reference["roc_auc"]) - float(row["roc_auc"])),
                }
            )
        utility_cost.sort(key=lambda r: float(r["epsilon"]))

    # A useful headline: the tightest epsilon that stays within one accuracy point.
    practical = next(
        (r for r in utility_cost if float(r["accuracy_points_lost"]) <= 1.0),
        None,
    )

    payload = {
        "experiment": NAME,
        "seed": seed,
        "privacy_utility": rows,
        "utility_cost": utility_cost,
        "membership_inference": attack_rows,
        "node_count_exposure": no_noise_exposure,
        "practical_operating_point": practical,
        "accounting": {
            "mechanism": "Gaussian mechanism on aggregated gradient and hessian histograms",
            "accountant": "Renyi differential privacy, converted to (epsilon, delta)",
            "delta": config.privacy.delta,
            "gradient_clip": config.privacy.grad_clip,
            "hessian_clip": config.privacy.hess_clip,
            "sensitivity": (
                "Each training row contributes to exactly one bin per sampled "
                "feature, so the L2 sensitivity of a release over m features is "
                "sqrt(m * (Cg^2 + Ch^2))."
            ),
            "assumptions": [
                "Example-level privacy for a single training run.",
                "Honest-but-curious server; secure aggregation hides individual client shares.",
                "Accounting covers every histogram release the protocol performs.",
                "No per-node row counts are transmitted, so growth control releases no unaccounted statistic.",
            ],
        },
        "interpretation": (
            "Attack AUC near 0.5 indicates no measurable membership leakage. The "
            "model-averaging baseline is expected to leak most because each shipped "
            "booster is fitted to a small shard and memorises it."
        ),
    }
    save_json(payload, NAME)
    save_csv(rows, "table06_privacy_utility")
    save_csv(attack_rows, "table06b_membership_inference")
    return payload


__all__ = ["NAME", "run"]
