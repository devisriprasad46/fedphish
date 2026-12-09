"""Baseline model zoo, implemented in pure NumPy with optional library wrappers."""

from fedphish.baselines.zoo import (
    GaussianNaiveBayes,
    LogisticRegression,
    MLPClassifier,
    RandomForest,
    StandardizingImputer,
    build_numpy_baselines,
    fit_and_time,
    optional_library_baselines,
)

__all__ = [
    "GaussianNaiveBayes",
    "LogisticRegression",
    "MLPClassifier",
    "RandomForest",
    "StandardizingImputer",
    "build_numpy_baselines",
    "fit_and_time",
    "optional_library_baselines",
]
