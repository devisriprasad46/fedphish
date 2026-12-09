"""Empirical privacy leakage measurement via membership inference.

Why measure, not assert
-----------------------
The system this replaces claimed privacy preservation on the grounds that raw
data stayed local, while broadcasting fully trained boosters to every
participant. Those boosters carry per-node ``leaf_count`` and ``internal_count``
fields: exact tallies of how many training rows reached each region of feature
space. That is a direct channel for membership inference, so the claim was
unsupported.

This module quantifies leakage instead of asserting its absence, using the
standard loss-based membership-inference attack. The adversary observes a
model's per-example loss and predicts "member" when the loss is low. Attack
advantage is measured as the AUC of that score for separating training members
from held-out non-members:

  AUC ~ 0.5  no measurable leakage
  AUC > 0.5  the model's confidence discloses membership

We report the attack AUC for three protocols under identical conditions:

1. **Booster-sharing ensemble** -- the prior approach, whose per-client models are
   trained to convergence on small local shards and therefore memorise them.
2. **FedHistGBDT without noise** -- one global ensemble, no per-node counts
   transmitted.
3. **FedHistGBDT with differential privacy** -- the same protocol with calibrated
   Gaussian noise on the aggregated histograms.

A count-exposure attack is also implemented: it exploits node row-counts directly
when a protocol publishes them, which shows why declining to transmit counts is a
design decision and not an omission.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from fedphish.eval.metrics import roc_auc
from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()


def per_example_loss(y_true: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Cross-entropy loss for each row, the attacker's raw signal."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probability, dtype=np.float64).ravel(), 1e-7, 1 - 1e-7)
    return -(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))


def loss_based_attack(
    member_labels: np.ndarray,
    member_probability: np.ndarray,
    nonmember_labels: np.ndarray,
    nonmember_probability: np.ndarray,
) -> Dict[str, float]:
    """Loss-based membership inference (Yeom et al. style).

    The attacker's score is negative loss, so lower loss means a stronger
    membership prediction. Balanced sampling keeps the attack AUC interpretable:
    0.5 is the no-leakage baseline regardless of split sizes.
    """
    member_loss = per_example_loss(member_labels, member_probability)
    nonmember_loss = per_example_loss(nonmember_labels, nonmember_probability)

    n = int(min(member_loss.size, nonmember_loss.size))
    if n == 0:
        return {"attack_auc": float("nan"), "attack_advantage": float("nan"), "n_per_class": 0}

    generator = np.random.default_rng(0)
    member_sample = member_loss[generator.choice(member_loss.size, n, replace=False)]
    nonmember_sample = nonmember_loss[generator.choice(nonmember_loss.size, n, replace=False)]

    membership = np.concatenate([np.ones(n, dtype=np.int8), np.zeros(n, dtype=np.int8)])
    attack_score = -np.concatenate([member_sample, nonmember_sample])
    auc = roc_auc(membership, attack_score)

    # Threshold-based advantage at the optimal loss cut-off.
    combined = np.concatenate([member_sample, nonmember_sample])
    candidates = np.quantile(combined, np.linspace(0.01, 0.99, 99))
    best_advantage = 0.0
    best_threshold = float("nan")
    for tau in candidates:
        true_positive = float(np.mean(member_sample <= tau))
        false_positive = float(np.mean(nonmember_sample <= tau))
        advantage = true_positive - false_positive
        if advantage > best_advantage:
            best_advantage = advantage
            best_threshold = float(tau)

    return {
        "attack_auc": float(auc),
        "attack_advantage": float(best_advantage),
        "optimal_loss_threshold": best_threshold,
        "mean_member_loss": float(member_sample.mean()),
        "mean_nonmember_loss": float(nonmember_sample.mean()),
        "generalization_gap": float(nonmember_sample.mean() - member_sample.mean()),
        "n_per_class": n,
    }


def confidence_gap_attack(
    member_labels: np.ndarray,
    member_probability: np.ndarray,
    nonmember_labels: np.ndarray,
    nonmember_probability: np.ndarray,
) -> Dict[str, float]:
    """Attack on the confidence assigned to the true class.

    A second, weaker attack is reported so that the leakage conclusion does not
    rest on a single adversary construction.
    """
    def true_class_confidence(labels: np.ndarray, probability: np.ndarray) -> np.ndarray:
        labels = np.asarray(labels, dtype=np.float64).ravel()
        p = np.asarray(probability, dtype=np.float64).ravel()
        return np.where(labels == 1, p, 1.0 - p)

    member = true_class_confidence(member_labels, member_probability)
    nonmember = true_class_confidence(nonmember_labels, nonmember_probability)
    n = int(min(member.size, nonmember.size))
    if n == 0:
        return {"attack_auc": float("nan"), "n_per_class": 0}

    generator = np.random.default_rng(1)
    member_sample = member[generator.choice(member.size, n, replace=False)]
    nonmember_sample = nonmember[generator.choice(nonmember.size, n, replace=False)]
    membership = np.concatenate([np.ones(n, dtype=np.int8), np.zeros(n, dtype=np.int8)])
    scores = np.concatenate([member_sample, nonmember_sample])
    return {
        "attack_auc": float(roc_auc(membership, scores)),
        "mean_member_confidence": float(member_sample.mean()),
        "mean_nonmember_confidence": float(nonmember_sample.mean()),
        "n_per_class": n,
    }


def node_count_exposure(trees: Sequence[object]) -> Dict[str, object]:
    """Quantify how much row-level information a protocol's model file exposes.

    Any protocol that transmits per-node row counts hands the adversary a set of
    exact aggregate queries over the training set. This function reports how many
    such queries a given model would leak, which is the argument for constraining
    growth by hessian mass instead of by row count.
    """
    exposed = 0
    nodes = 0
    for tree in trees:
        counts = getattr(tree, "leaf_count", None)
        internal = getattr(tree, "internal_count", None)
        n_nodes = int(getattr(tree, "n_nodes", 0))
        nodes += n_nodes
        if counts is not None:
            exposed += len(counts)
        if internal is not None:
            exposed += len(internal)
    return {
        "n_nodes": nodes,
        "n_exact_count_queries_exposed": exposed,
        "exposes_row_counts": bool(exposed > 0),
        "note": (
            "FedHistGBDT transmits no per-node row counts; growth is constrained "
            "by hessian mass, which is already covered by the DP analysis."
        ),
    }


def compare_protocols(
    scored: Dict[str, Dict[str, np.ndarray]],
) -> List[Dict[str, object]]:
    """Run both attacks against several protocols and rank the leakage.

    ``scored`` maps a protocol name to a dictionary with keys
    ``member_labels``, ``member_probability``, ``nonmember_labels`` and
    ``nonmember_probability``.
    """
    rows: List[Dict[str, object]] = []
    for name, payload in scored.items():
        loss_attack = loss_based_attack(
            payload["member_labels"],
            payload["member_probability"],
            payload["nonmember_labels"],
            payload["nonmember_probability"],
        )
        confidence_attack = confidence_gap_attack(
            payload["member_labels"],
            payload["member_probability"],
            payload["nonmember_labels"],
            payload["nonmember_probability"],
        )
        rows.append(
            {
                "protocol": name,
                "loss_attack_auc": loss_attack["attack_auc"],
                "loss_attack_advantage": loss_attack["attack_advantage"],
                "confidence_attack_auc": confidence_attack["attack_auc"],
                "generalization_gap": loss_attack["generalization_gap"],
                "n_per_class": loss_attack["n_per_class"],
            }
        )
        LOGGER.info(
            "membership inference vs %s: loss-attack AUC %.4f, advantage %.4f",
            name,
            loss_attack["attack_auc"],
            loss_attack["attack_advantage"],
        )
    rows.sort(key=lambda r: -float(r["loss_attack_auc"]))
    return rows


__all__ = [
    "compare_protocols",
    "confidence_gap_attack",
    "loss_based_attack",
    "node_count_exposure",
    "per_example_loss",
]
