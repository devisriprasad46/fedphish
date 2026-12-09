"""Evaluation layer: metrics, statistics, conformal control, privacy attacks."""

from fedphish.eval.attacks import (
    compare_protocols,
    confidence_gap_attack,
    loss_based_attack,
    node_count_exposure,
    per_example_loss,
)
from fedphish.eval.conformal import (
    ConformalPolicy,
    calibrate,
    conformal_threshold,
    conformal_threshold_upper,
    evaluate_policy,
    sweep,
)
from fedphish.eval.metrics import (
    average_precision,
    brier_score,
    confusion,
    evaluate,
    expected_calibration_error,
    fpr_at_tpr,
    log_loss,
    precision_recall_curve,
    roc_auc,
    roc_curve,
    tpr_at_fpr,
)
from fedphish.eval.stats import (
    aggregate_seeds,
    bootstrap_ci,
    format_mean_std,
    holm_bonferroni,
    mcnemar,
    paired_bootstrap_difference,
)

__all__ = [
    "ConformalPolicy",
    "aggregate_seeds",
    "average_precision",
    "bootstrap_ci",
    "brier_score",
    "calibrate",
    "compare_protocols",
    "confidence_gap_attack",
    "conformal_threshold",
    "conformal_threshold_upper",
    "confusion",
    "evaluate",
    "evaluate_policy",
    "expected_calibration_error",
    "format_mean_std",
    "fpr_at_tpr",
    "holm_bonferroni",
    "log_loss",
    "loss_based_attack",
    "mcnemar",
    "node_count_exposure",
    "paired_bootstrap_difference",
    "per_example_loss",
    "precision_recall_curve",
    "roc_auc",
    "roc_curve",
    "sweep",
    "tpr_at_fpr",
]
