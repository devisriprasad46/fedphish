"""Classification metrics implemented from first principles in NumPy.

Every number the paper reports comes from this module, so the definitions are
written out explicitly rather than delegated to a library. Two choices are worth
noting:

* **ROC-AUC and average precision use exact rank-based computations** with proper
  tie handling. Trapezoidal integration over a coarse threshold grid, which many
  ad-hoc implementations use, biases AUC upward on datasets with heavy score
  ties.
* **Average precision is the step-wise sum**, ``sum (R_k - R_{k-1}) * P_k``, not
  the interpolated area under a smoothed PR curve. The two differ materially on
  imbalanced problems and only the former is a consistent estimator.

Security-relevant operating points (FPR at fixed TPR, TPR at fixed FPR) are
reported alongside the usual aggregate scores, because a phishing filter is
deployed at a fixed false-positive budget, not at 0.5.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    """Return ``(tn, fp, fn, tp)``."""
    y_true = np.asarray(y_true).astype(np.int8).ravel()
    y_pred = np.asarray(y_pred).astype(np.int8).ravel()
    tp = int(np.count_nonzero((y_true == 1) & (y_pred == 1)))
    tn = int(np.count_nonzero((y_true == 0) & (y_pred == 0)))
    fp = int(np.count_nonzero((y_true == 0) & (y_pred == 1)))
    fn = int(np.count_nonzero((y_true == 1) & (y_pred == 0)))
    return tn, fp, fn, tp


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """Average ranks with tie handling (equivalent to scipy's 'average' method)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    i = 0
    while i < sorted_values.size:
        j = i
        while j + 1 < sorted_values.size and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        average_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = average_rank
        i = j + 1
    return ranks


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via the Mann-Whitney U statistic.

    Tied scores contribute 0.5, which is the correct treatment and is what makes
    this agree with the rank-based definition rather than a threshold sweep.
    """
    y_true = np.asarray(y_true).astype(np.int8).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n_positive = int(np.count_nonzero(y_true == 1))
    n_negative = int(y_true.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = _rankdata_average(scores)
    positive_rank_sum = float(ranks[y_true == 1].sum())
    u = positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    return float(u / (n_positive * n_negative))


def roc_curve(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(fpr, tpr, thresholds)`` at every distinct score."""
    y_true = np.asarray(y_true).astype(np.int8).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = y_true[order]

    distinct = np.flatnonzero(np.diff(sorted_scores))
    threshold_idx = np.append(distinct, sorted_labels.size - 1)

    tps = np.cumsum(sorted_labels == 1)[threshold_idx]
    fps = np.cumsum(sorted_labels == 0)[threshold_idx]
    n_positive = max(int(np.count_nonzero(y_true == 1)), 1)
    n_negative = max(int(np.count_nonzero(y_true == 0)), 1)

    tpr = np.concatenate([[0.0], tps / n_positive])
    fpr = np.concatenate([[0.0], fps / n_negative])
    thresholds = np.concatenate([[np.inf], sorted_scores[threshold_idx]])
    return fpr, tpr, thresholds


def precision_recall_curve(
    y_true: np.ndarray, scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(precision, recall, thresholds)``."""
    y_true = np.asarray(y_true).astype(np.int8).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = y_true[order]

    distinct = np.flatnonzero(np.diff(sorted_scores))
    threshold_idx = np.append(distinct, sorted_labels.size - 1)

    tps = np.cumsum(sorted_labels == 1)[threshold_idx].astype(np.float64)
    fps = np.cumsum(sorted_labels == 0)[threshold_idx].astype(np.float64)
    n_positive = max(int(np.count_nonzero(y_true == 1)), 1)

    precision = np.divide(tps, tps + fps, out=np.ones_like(tps), where=(tps + fps) > 0)
    recall = tps / n_positive
    return precision, recall, sorted_scores[threshold_idx]


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Step-wise average precision (the consistent estimator of PR-AUC)."""
    precision, recall, _ = precision_recall_curve(y_true, scores)
    if precision.size == 0:
        return float("nan")
    recall_shift = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_shift) * precision))


def brier_score(y_true: np.ndarray, probability: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    probability = np.asarray(probability, dtype=np.float64).ravel()
    return float(np.mean((probability - y_true) ** 2))


def log_loss(y_true: np.ndarray, probability: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probability, dtype=np.float64).ravel(), 1e-7, 1 - 1e-7)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def expected_calibration_error(
    y_true: np.ndarray, probability: np.ndarray, n_bins: int = 15
) -> Tuple[float, List[Dict[str, float]]]:
    """Equal-width ECE plus the reliability-diagram data.

    Calibration matters operationally: a three-way block/warn/allow policy is only
    meaningful if the score can be read as a probability.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    probability = np.asarray(probability, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    assignment = np.clip(np.digitize(probability, edges[1:-1], right=False), 0, n_bins - 1)

    ece = 0.0
    bins: List[Dict[str, float]] = []
    total = float(probability.size)
    for b in range(n_bins):
        members = assignment == b
        count = int(np.count_nonzero(members))
        if count == 0:
            bins.append(
                {
                    "bin": b,
                    "lower": float(edges[b]),
                    "upper": float(edges[b + 1]),
                    "count": 0,
                    "mean_predicted": float("nan"),
                    "observed_rate": float("nan"),
                }
            )
            continue
        mean_predicted = float(probability[members].mean())
        observed = float(y_true[members].mean())
        ece += (count / total) * abs(mean_predicted - observed)
        bins.append(
            {
                "bin": b,
                "lower": float(edges[b]),
                "upper": float(edges[b + 1]),
                "count": count,
                "mean_predicted": mean_predicted,
                "observed_rate": observed,
            }
        )
    return float(ece), bins


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> Dict[str, float]:
    """Highest achievable TPR subject to ``FPR <= target_fpr``."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    viable = np.flatnonzero(fpr <= target_fpr)
    if viable.size == 0:
        return {"target_fpr": float(target_fpr), "tpr": 0.0, "achieved_fpr": 0.0, "threshold": float("inf")}
    best = int(viable[np.argmax(tpr[viable])])
    return {
        "target_fpr": float(target_fpr),
        "tpr": float(tpr[best]),
        "achieved_fpr": float(fpr[best]),
        "threshold": float(thresholds[best]),
    }


def fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float) -> Dict[str, float]:
    """Lowest achievable FPR subject to ``TPR >= target_tpr``."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    viable = np.flatnonzero(tpr >= target_tpr)
    if viable.size == 0:
        return {"target_tpr": float(target_tpr), "fpr": 1.0, "achieved_tpr": 1.0, "threshold": -float("inf")}
    best = int(viable[np.argmin(fpr[viable])])
    return {
        "target_tpr": float(target_tpr),
        "fpr": float(fpr[best]),
        "achieved_tpr": float(tpr[best]),
        "threshold": float(thresholds[best]),
    }


def evaluate(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float = 0.5,
    prefix: str = "",
) -> Dict[str, float]:
    """Full metric dictionary for one model on one split."""
    y_true = np.asarray(y_true).astype(np.int8).ravel()
    probability = np.asarray(probability, dtype=np.float64).ravel()
    predictions = (probability >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion(y_true, predictions)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    balanced = 0.5 * (recall + specificity)

    numerator = (tp * tn) - (fp * fn)
    denominator = float(np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))
    mcc = numerator / denominator if denominator > 0 else 0.0

    ece, _ = expected_calibration_error(y_true, probability)
    metrics = {
        "accuracy": float((tp + tn) / max(y_true.size, 1)),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float(balanced),
        "mcc": float(mcc),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "roc_auc": roc_auc(y_true, probability),
        "average_precision": average_precision(y_true, probability),
        "log_loss": log_loss(y_true, probability),
        "brier": brier_score(y_true, probability),
        "ece": float(ece),
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "n": int(y_true.size),
    }
    metrics["tpr_at_fpr_0.01"] = tpr_at_fpr(y_true, probability, 0.01)["tpr"]
    metrics["tpr_at_fpr_0.001"] = tpr_at_fpr(y_true, probability, 0.001)["tpr"]
    metrics["fpr_at_tpr_0.95"] = fpr_at_tpr(y_true, probability, 0.95)["fpr"]

    if prefix:
        return {f"{prefix}_{k}": v for k, v in metrics.items()}
    return metrics


__all__ = [
    "average_precision",
    "brier_score",
    "confusion",
    "evaluate",
    "expected_calibration_error",
    "fpr_at_tpr",
    "log_loss",
    "precision_recall_curve",
    "roc_auc",
    "roc_curve",
    "tpr_at_fpr",
]
