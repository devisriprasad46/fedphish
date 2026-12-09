"""Stratified train / calibration / test splitting.


Splits the preprocessed dataset into stratified train, calib (calibration), and test sets.
Keeps calibration and test data separate so conformal thresholds and metrics remain unbiased.


The calibration split is not optional decoration: it is what makes the
conformal false-positive guarantee in :mod:`fedphish.eval.conformal` valid. The
threshold must be chosen on data the model never saw during training and never
sees during reporting, otherwise the coverage guarantee is void.

Splits are stratified on the label, seeded, and reproducible across machines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from fedphish.config import DataConfig
from fedphish.data.preprocess import DatasetBundle
from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()


@dataclass
class SplitBundle:
    """Index arrays plus materialised matrices for each split."""

    features: List[str]
    train_idx: np.ndarray
    calib_idx: np.ndarray
    test_idx: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    X_calib: np.ndarray
    y_calib: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray

    def summary(self) -> Dict[str, object]:
        def describe(name: str, y: np.ndarray) -> Dict[str, object]:
            return {
                "split": name,
                "n": int(y.shape[0]),
                "n_positive": int((y == 1).sum()),
                "n_negative": int((y == 0).sum()),
                "positive_rate": float((y == 1).mean()) if y.size else 0.0,
            }

        return {
            "n_features": len(self.features),
            "splits": [
                describe("train", self.y_train),
                describe("calibration", self.y_calib),
                describe("test", self.y_test),
            ],
        }

    def subset_features(self, keep: List[str]) -> "SplitBundle":
        """Restrict every split to ``keep`` while preserving row identity."""
        index = [self.features.index(name) for name in keep]
        return SplitBundle(
            features=list(keep),
            train_idx=self.train_idx,
            calib_idx=self.calib_idx,
            test_idx=self.test_idx,
            X_train=np.ascontiguousarray(self.X_train[:, index]),
            y_train=self.y_train,
            X_calib=np.ascontiguousarray(self.X_calib[:, index]),
            y_calib=self.y_calib,
            X_test=np.ascontiguousarray(self.X_test[:, index]),
            y_test=self.y_test,
        )


def stratified_three_way(
    y: np.ndarray,
    train_frac: float,
    calib_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return stratified train / calibration / test index arrays.

    Stratification is performed independently inside each class so the label
    balance of every split matches the population to within one row.
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must lie in (0, 1)")
    if not 0.0 <= calib_frac < 1.0:
        raise ValueError("calib_frac must lie in [0, 1)")
    if train_frac + calib_frac >= 1.0:
        raise ValueError("train_frac + calib_frac must leave room for a test split")

    generator = np.random.default_rng(seed)
    train_parts: List[np.ndarray] = []
    calib_parts: List[np.ndarray] = []
    test_parts: List[np.ndarray] = []

    for label in np.unique(y):
        members = np.flatnonzero(y == label)
        generator.shuffle(members)
        n = members.size
        n_train = int(round(train_frac * n))
        n_calib = int(round(calib_frac * n))
        n_train = min(n_train, n - 2) if n >= 3 else n
        n_calib = min(n_calib, n - n_train - 1) if n - n_train - 1 > 0 else 0
        train_parts.append(members[:n_train])
        calib_parts.append(members[n_train : n_train + n_calib])
        test_parts.append(members[n_train + n_calib :])

    train_idx = np.sort(np.concatenate(train_parts))
    calib_idx = np.sort(np.concatenate(calib_parts)) if calib_parts else np.array([], dtype=int)
    test_idx = np.sort(np.concatenate(test_parts))

    overlap = (
        np.intersect1d(train_idx, calib_idx).size
        + np.intersect1d(train_idx, test_idx).size
        + np.intersect1d(calib_idx, test_idx).size
    )
    if overlap:
        raise RuntimeError("splits overlap; this is a bug")
    if train_idx.size + calib_idx.size + test_idx.size != y.shape[0]:
        raise RuntimeError("splits do not partition the dataset; this is a bug")
    return train_idx, calib_idx, test_idx


def make_splits(
    bundle: DatasetBundle,
    config: Optional[DataConfig] = None,
    seed: Optional[int] = None,
) -> SplitBundle:
    """Split a :class:`DatasetBundle` into train / calibration / test."""
    config = config or DataConfig()
    split_seed = config.split_seed if seed is None else seed
    train_idx, calib_idx, test_idx = stratified_three_way(
        bundle.y, config.train_frac, config.calib_frac, split_seed
    )
    splits = SplitBundle(
        features=list(bundle.features),
        train_idx=train_idx,
        calib_idx=calib_idx,
        test_idx=test_idx,
        X_train=np.ascontiguousarray(bundle.X[train_idx]),
        y_train=bundle.y[train_idx],
        X_calib=np.ascontiguousarray(bundle.X[calib_idx]),
        y_calib=bundle.y[calib_idx],
        X_test=np.ascontiguousarray(bundle.X[test_idx]),
        y_test=bundle.y[test_idx],
    )
    LOGGER.info(
        "split (seed=%d): train=%d calib=%d test=%d | positive rate %.4f / %.4f / %.4f",
        split_seed,
        train_idx.size,
        calib_idx.size,
        test_idx.size,
        float((splits.y_train == 1).mean()),
        float((splits.y_calib == 1).mean()) if calib_idx.size else 0.0,
        float((splits.y_test == 1).mean()),
    )
    return splits


__all__ = ["SplitBundle", "make_splits", "stratified_three_way"]
