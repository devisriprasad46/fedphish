"""Statistical significance and uncertainty quantification.

A reviewer's objection to a headline number is almost always "compared to what,
and is the difference real?". This module answers both, using only NumPy:

* **Bootstrap confidence intervals** on any metric, by resampling test rows.
  Percentile intervals are used, which require no normality assumption.
* **McNemar's test** for paired classifier comparison on the same test set. This
  is the correct test here because both models see identical rows, so an unpaired
  test would be needlessly conservative. The exact binomial version is used for
  small discordant counts and the chi-square approximation with continuity
  correction otherwise.
* **Paired bootstrap** on metric differences, which handles AUC and F1 where
  McNemar does not apply because those are not per-row decisions.
* **Holm-Bonferroni correction**, because comparing one method against several
  baselines is a multiple-comparison problem and reporting uncorrected p-values
  across a whole table inflates false discoveries.

Everything is seeded and therefore reproducible.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_iterations: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Dict[str, float]:
    """Percentile bootstrap confidence interval for a metric.

    Resampling is stratified by class so that every replicate contains both
    classes; without this, replicates can be degenerate and AUC undefined.
    """
    y_true = np.asarray(y_true).astype(np.int8).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    generator = np.random.default_rng(seed)

    positive_idx = np.flatnonzero(y_true == 1)
    negative_idx = np.flatnonzero(y_true == 0)
    point = float(metric(y_true, scores))

    replicates = np.empty(n_iterations, dtype=np.float64)
    for i in range(n_iterations):
        sampled_positive = generator.integers(0, positive_idx.size, positive_idx.size)
        sampled_negative = generator.integers(0, negative_idx.size, negative_idx.size)
        rows = np.concatenate([positive_idx[sampled_positive], negative_idx[sampled_negative]])
        replicates[i] = metric(y_true[rows], scores[rows])

    finite = replicates[np.isfinite(replicates)]
    lower_q = 100.0 * (1.0 - confidence) / 2.0
    upper_q = 100.0 - lower_q
    return {
        "point": point,
        "lower": float(np.percentile(finite, lower_q)) if finite.size else float("nan"),
        "upper": float(np.percentile(finite, upper_q)) if finite.size else float("nan"),
        "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "n_iterations": int(n_iterations),
        "confidence": float(confidence),
    }


def _log_binomial_tail(n: int, k: int) -> float:
    """Exact two-sided binomial p-value for p=0.5, computed in log space."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    total = 0.0
    for i in range(0, k + 1):
        total += math.exp(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * math.log(0.5)
        )
    return float(min(1.0, 2.0 * total))


def mcnemar(
    y_true: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
) -> Dict[str, float]:
    """Paired McNemar test comparing two classifiers on identical test rows.

    ``b`` counts rows where A is right and B is wrong; ``c`` the reverse. Only the
    discordant pairs carry information, which is exactly why this test is the
    right one for paired decisions.
    """
    y_true = np.asarray(y_true).astype(np.int8).ravel()
    a_correct = np.asarray(predictions_a).astype(np.int8).ravel() == y_true
    b_correct = np.asarray(predictions_b).astype(np.int8).ravel() == y_true

    only_a = int(np.count_nonzero(a_correct & ~b_correct))
    only_b = int(np.count_nonzero(~a_correct & b_correct))
    discordant = only_a + only_b

    if discordant == 0:
        return {
            "only_a_correct": only_a,
            "only_b_correct": only_b,
            "discordant": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "test": "degenerate (no discordant pairs)",
        }

    if discordant < 25:
        p_value = _log_binomial_tail(discordant, min(only_a, only_b))
        statistic = float(min(only_a, only_b))
        test = "exact binomial"
    else:
        statistic = float((abs(only_a - only_b) - 1.0) ** 2 / discordant)
        # Survival function of chi-square with one degree of freedom, expressed
        # through the complementary error function to avoid a SciPy dependency.
        p_value = float(math.erfc(math.sqrt(statistic / 2.0)))
        test = "chi-square with continuity correction"

    return {
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "discordant": discordant,
        "statistic": statistic,
        "p_value": float(min(1.0, max(0.0, p_value))),
        "test": test,
    }


def paired_bootstrap_difference(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_iterations: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Bootstrap the difference ``metric(A) - metric(B)`` on shared resamples.

    Using the same resampled rows for both models cancels the shared sampling
    noise, which is what makes this sensitive enough to detect small but real
    differences in ranking metrics such as ROC-AUC.
    """
    y_true = np.asarray(y_true).astype(np.int8).ravel()
    scores_a = np.asarray(scores_a, dtype=np.float64).ravel()
    scores_b = np.asarray(scores_b, dtype=np.float64).ravel()
    generator = np.random.default_rng(seed)

    positive_idx = np.flatnonzero(y_true == 1)
    negative_idx = np.flatnonzero(y_true == 0)
    observed = float(metric(y_true, scores_a) - metric(y_true, scores_b))

    differences = np.empty(n_iterations, dtype=np.float64)
    for i in range(n_iterations):
        sampled_positive = generator.integers(0, positive_idx.size, positive_idx.size)
        sampled_negative = generator.integers(0, negative_idx.size, negative_idx.size)
        rows = np.concatenate([positive_idx[sampled_positive], negative_idx[sampled_negative]])
        differences[i] = metric(y_true[rows], scores_a[rows]) - metric(y_true[rows], scores_b[rows])

    finite = differences[np.isfinite(differences)]
    # Two-sided bootstrap p-value: how often the sign of the replicate difference
    # contradicts the observed effect.
    if finite.size:
        contradictions = float(np.count_nonzero(np.sign(finite) != np.sign(observed)))
        p_value = min(1.0, 2.0 * (contradictions + 1.0) / (finite.size + 1.0))
    else:
        p_value = 1.0

    return {
        "difference": observed,
        "lower": float(np.percentile(finite, 2.5)) if finite.size else float("nan"),
        "upper": float(np.percentile(finite, 97.5)) if finite.size else float("nan"),
        "p_value": float(p_value),
        "n_iterations": int(n_iterations),
    }


def holm_bonferroni(p_values: Sequence[float], family_alpha: float = 0.05) -> List[Dict[str, object]]:
    """Holm-Bonferroni step-down correction for a family of comparisons."""
    values = list(p_values)
    m = len(values)
    order = sorted(range(m), key=lambda i: values[i])
    results: List[Dict[str, object]] = [{} for _ in range(m)]
    running_max = 0.0
    for rank, index in enumerate(order):
        adjusted = min(1.0, (m - rank) * values[index])
        running_max = max(running_max, adjusted)
        results[index] = {
            "p_value": float(values[index]),
            "p_adjusted": float(running_max),
            "rank": rank + 1,
            "significant": bool(running_max <= family_alpha),
        }
    return results


def aggregate_seeds(values: Sequence[float]) -> Dict[str, float]:
    """Mean, standard deviation and standard error across seed repetitions.

    Reporting mean plus standard deviation over independent seeds is the minimum
    a reviewer needs to judge whether a reported gap exceeds run-to-run noise.
    """
    array = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if array.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "sem": float("nan"), "n": 0}
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "sem": float(std / math.sqrt(array.size)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "n": int(array.size),
    }


def format_mean_std(stats: Dict[str, float], decimals: int = 4) -> str:
    """Render ``mean +/- std`` for tables."""
    if not np.isfinite(stats.get("mean", float("nan"))):
        return "n/a"
    return f"{stats['mean']:.{decimals}f} +/- {stats.get('std', 0.0):.{decimals}f}"


__all__ = [
    "aggregate_seeds",
    "bootstrap_ci",
    "format_mean_std",
    "holm_bonferroni",
    "mcnemar",
    "paired_bootstrap_difference",
]
