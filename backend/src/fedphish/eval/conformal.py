"""Distribution-free false-positive control by conformal thresholding.

The operational problem
-----------------------
A phishing filter that blocks 1 percent of legitimate traffic is unusable at web
scale, yet accuracy-at-0.5 reporting hides exactly that. The original system
reported 95.99 percent accuracy while its own confusion matrix implied a 5.14
percent false-positive rate: roughly one in twenty legitimate sites blocked.

The guarantee
-------------
We select the decision threshold on a held-out calibration split using only the
*negative* class, which turns threshold selection into a one-sided conformal
prediction problem. Let ``s_1, ..., s_n`` be the calibration scores of the
legitimate examples and let ``alpha`` be the target false-positive rate. Set

    k = ceil((n + 1) * (1 - alpha))
    tau = the k-th smallest calibration negative score

and block whenever ``score >= tau``. If the calibration negatives and the test
negatives are exchangeable, then for a fresh legitimate example

    P(score >= tau) <= alpha

The bound is marginal over the draw of the calibration set, holds for any scoring
function and any data distribution, and requires no parametric assumption and no
calibration of the probabilities themselves. It is the standard conformal
p-value construction applied to the null class.

Why this matters for the paper
------------------------------
It converts a vague claim ("high accuracy") into a falsifiable one: at a stated
budget alpha, the achieved test false-positive rate must fall at or below alpha,
and we report the achieved rate next to the target for every operating point.
The residual gap is finite-sample slack of order ``1/n``, which shrinks visibly
as the calibration split grows -- itself a useful diagnostic to plot.

A three-way policy follows naturally: block above the strict threshold, allow
below a permissive threshold chosen to control false negatives, and warn in
between. The warn band is where human judgement is worth soliciting, and its
width is a reportable cost of the guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()


def conformal_threshold(calibration_negative_scores: np.ndarray, alpha: float) -> float:
    """Threshold guaranteeing a marginal false-positive rate of at most ``alpha``.

    >>> scores = np.linspace(0, 1, 100)
    >>> t = conformal_threshold(scores, 0.10)
    >>> bool(t > 0.85)
    True
    """
    scores = np.sort(np.asarray(calibration_negative_scores, dtype=np.float64).ravel())
    n = scores.size
    if n == 0:
        raise ValueError("conformal calibration requires at least one negative example")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")

    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        # The budget is finer than the calibration set can certify; the only
        # conservative choice is to block nothing on the basis of this split.
        return float(np.nextafter(scores[-1], np.inf))
    return float(scores[k - 1])


def conformal_threshold_upper(calibration_positive_scores: np.ndarray, beta: float) -> float:
    """Symmetric construction on the positive class, bounding false negatives.

    Allowing traffic strictly below this threshold keeps the missed-phishing rate
    at or below ``beta`` by the same exchangeability argument.
    """
    scores = np.sort(np.asarray(calibration_positive_scores, dtype=np.float64).ravel())
    n = scores.size
    if n == 0:
        raise ValueError("conformal calibration requires at least one positive example")
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie in (0, 1)")
    k = int(np.floor((n + 1) * beta))
    if k < 1:
        return float(np.nextafter(scores[0], -np.inf))
    return float(scores[k - 1])


@dataclass
class ConformalPolicy:
    """A calibrated three-way decision policy."""

    alpha: float
    beta: float
    block_threshold: float
    allow_threshold: float
    n_calibration_negative: int
    n_calibration_positive: int

    @property
    def has_warn_band(self) -> bool:
        return self.allow_threshold < self.block_threshold

    def decide(self, scores: np.ndarray) -> np.ndarray:
        """Return 2 for block, 1 for warn, 0 for allow."""
        scores = np.asarray(scores, dtype=np.float64).ravel()
        decision = np.ones(scores.size, dtype=np.int8)
        decision[scores >= self.block_threshold] = 2
        decision[scores < self.allow_threshold] = 0
        return decision

    def label(self, score: float) -> str:
        if score >= self.block_threshold:
            return "BLOCK"
        if score < self.allow_threshold:
            return "ALLOW"
        return "WARN"

    def to_dict(self) -> Dict[str, object]:
        return {
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "block_threshold": float(self.block_threshold),
            "allow_threshold": float(self.allow_threshold),
            "n_calibration_negative": int(self.n_calibration_negative),
            "n_calibration_positive": int(self.n_calibration_positive),
            "has_warn_band": bool(self.has_warn_band),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "ConformalPolicy":
        return cls(
            alpha=float(payload["alpha"]),
            beta=float(payload["beta"]),
            block_threshold=float(payload["block_threshold"]),
            allow_threshold=float(payload["allow_threshold"]),
            n_calibration_negative=int(payload.get("n_calibration_negative", 0)),
            n_calibration_positive=int(payload.get("n_calibration_positive", 0)),
        )


def calibrate(
    calibration_scores: np.ndarray,
    calibration_labels: np.ndarray,
    alpha: float,
    beta: float,
) -> ConformalPolicy:
    """Fit a three-way policy on the calibration split."""
    scores = np.asarray(calibration_scores, dtype=np.float64).ravel()
    labels = np.asarray(calibration_labels).astype(np.int8).ravel()
    negatives = scores[labels == 0]
    positives = scores[labels == 1]

    block = conformal_threshold(negatives, alpha)
    allow = conformal_threshold_upper(positives, beta)
    policy = ConformalPolicy(
        alpha=alpha,
        beta=beta,
        block_threshold=block,
        allow_threshold=min(allow, block),
        n_calibration_negative=int(negatives.size),
        n_calibration_positive=int(positives.size),
    )
    LOGGER.info(
        "conformal calibration: alpha=%.4f -> block>=%.6f | beta=%.4f -> allow<%.6f "
        "(n_neg=%d, n_pos=%d)",
        alpha,
        policy.block_threshold,
        beta,
        policy.allow_threshold,
        negatives.size,
        positives.size,
    )
    return policy


def evaluate_policy(
    policy: ConformalPolicy,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
) -> Dict[str, float]:
    """Verify the guarantee on the test split and quantify the warn band."""
    scores = np.asarray(test_scores, dtype=np.float64).ravel()
    labels = np.asarray(test_labels).astype(np.int8).ravel()
    decisions = policy.decide(scores)

    negatives = labels == 0
    positives = labels == 1
    n_negative = int(np.count_nonzero(negatives))
    n_positive = int(np.count_nonzero(positives))

    blocked_negative = int(np.count_nonzero((decisions == 2) & negatives))
    allowed_positive = int(np.count_nonzero((decisions == 0) & positives))
    blocked_positive = int(np.count_nonzero((decisions == 2) & positives))

    achieved_fpr = blocked_negative / n_negative if n_negative else 0.0
    achieved_fnr = allowed_positive / n_positive if n_positive else 0.0

    return {
        "target_fpr": float(policy.alpha),
        "achieved_fpr": float(achieved_fpr),
        "fpr_guarantee_holds": bool(achieved_fpr <= policy.alpha + 1e-12),
        "fpr_slack": float(policy.alpha - achieved_fpr),
        "target_fnr": float(policy.beta),
        "achieved_fnr": float(achieved_fnr),
        "block_recall": float(blocked_positive / n_positive) if n_positive else 0.0,
        "block_threshold": float(policy.block_threshold),
        "allow_threshold": float(policy.allow_threshold),
        "warn_rate": float(np.count_nonzero(decisions == 1) / max(scores.size, 1)),
        "block_rate": float(np.count_nonzero(decisions == 2) / max(scores.size, 1)),
        "allow_rate": float(np.count_nonzero(decisions == 0) / max(scores.size, 1)),
        "n_test": int(scores.size),
    }


def sweep(
    calibration_scores: np.ndarray,
    calibration_labels: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    alphas: Sequence[float],
    beta: float = 0.01,
) -> List[Dict[str, float]]:
    """Operating-point table across a range of false-positive budgets.

    This table is the paper's evidence that the guarantee is not vacuous: for
    every requested budget the achieved rate must sit at or below it, and recall
    is reported alongside so the cost of tightening the budget is visible.
    """
    rows: List[Dict[str, float]] = []
    for alpha in alphas:
        policy = calibrate(calibration_scores, calibration_labels, float(alpha), beta)
        row = evaluate_policy(policy, test_scores, test_labels)
        row["alpha"] = float(alpha)
        rows.append(row)
    return rows


__all__ = [
    "ConformalPolicy",
    "calibrate",
    "conformal_threshold",
    "conformal_threshold_upper",
    "evaluate_policy",
    "sweep",
]
