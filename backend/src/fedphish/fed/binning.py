"""Quantile binning with first-class missing-value handling.


Builds shared quantile bin edges across clients and converts continuous float features into uint8 bin codes.
Reserves a dedicated bin for NaN values so missing features get a learned default branch.


Histogram-based gradient boosting needs every feature mapped to a small integer
code. That mapping is where three of the original project's defects lived, so it
is worth being precise about the design:

* **Bin edges are fitted on training rows only.** Quantiles computed over train
  plus test are a textbook leak.
* **Missing values get their own bin** (index ``n_bins - 1``), never an imputed
  value. The tree learner then *learns* which side of each split missing rows
  belong on, so 'no query string' is modelled as its own category rather than as
  a number one below zero. This removes the need for any imputation statistic at
  serving time, which in turn removes the train/serve skew that reduced the
  original deployed model to a constant predictor.
* **Federated edges are derived from merged client sketches.** Each client
  publishes only a fixed-size vector of local order statistics, which the server
  averages. Nothing about individual rows is transmitted. This mirrors the
  standard construction used by horizontal federated boosting systems, where
  split finding depends on data *ordering* rather than raw values.

Codes are ``uint8`` (so ``max_bins <= 256``), which keeps the design matrix eight
times smaller than float32 and makes histogram accumulation cache-friendly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()

MAX_SUPPORTED_BINS = 256


@dataclass
class BinMapper:
    """Maps a float design matrix to compact integer bin codes.

    Attributes
    ----------
    max_bins:
        Total bins per feature *including* the reserved missing bin.
    edges_:
        Per-feature ascending split thresholds. ``len(edges_[j]) + 2`` is the
        number of codes feature ``j`` can take (value bins plus missing bin).
    missing_bin_:
        Code assigned to NaN, always ``max_bins - 1``.
    """

    max_bins: int = 64
    subsample: int = 200_000
    seed: int = 0
    edges_: List[np.ndarray] = field(default_factory=list)
    n_features_: int = 0
    missing_bin_: int = 0
    n_bins_: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 4 <= self.max_bins <= MAX_SUPPORTED_BINS:
            raise ValueError("max_bins must lie in [4, %d]" % MAX_SUPPORTED_BINS)
        self.missing_bin_ = self.max_bins - 1

    # -- fitting -------------------------------------------------------------

    def _column_edges(self, values: np.ndarray) -> np.ndarray:
        """Thresholds for one column, given its finite values."""
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.array([], dtype=np.float64)

        n_value_bins = self.max_bins - 1  # last code is reserved for missing
        distinct = np.unique(finite)
        if distinct.size <= n_value_bins:
            # Low-cardinality feature: put every distinct value in its own bin by
            # cutting at midpoints. Exact, no quantile approximation error.
            return ((distinct[:-1] + distinct[1:]) / 2.0).astype(np.float64)

        probabilities = np.linspace(0.0, 1.0, n_value_bins + 1)[1:-1]
        candidates = np.quantile(finite, probabilities)
        return np.unique(candidates).astype(np.float64)

    def fit(self, X: np.ndarray) -> "BinMapper":
        """Fit bin edges centrally (used for centralized baselines)."""
        X = np.asarray(X)
        self.n_features_ = int(X.shape[1])
        generator = np.random.default_rng(self.seed)
        rows = X.shape[0]
        if rows > self.subsample:
            sample = generator.choice(rows, size=self.subsample, replace=False)
            source = X[sample]
        else:
            source = X
        self.edges_ = [
            self._column_edges(source[:, j].astype(np.float64)) for j in range(self.n_features_)
        ]
        self.n_bins_ = [int(len(e) + 2) for e in self.edges_]
        LOGGER.info(
            "binning fitted: %d features, %d bins max, mean %.1f value bins per feature",
            self.n_features_,
            self.max_bins,
            float(np.mean([len(e) + 1 for e in self.edges_])),
        )
        return self

    def fit_federated(self, client_matrices: Sequence[np.ndarray]) -> "BinMapper":
        """Fit bin edges from per-client order-statistic sketches.

        Each client computes the same fixed quantile grid locally; the server
        averages the grids. Only ``max_bins`` numbers per feature per client are
        transmitted, and no client ever sees another client's rows.
        """
        if not client_matrices:
            raise ValueError("at least one client matrix is required")
        self.n_features_ = int(client_matrices[0].shape[1])
        for matrix in client_matrices:
            if matrix.shape[1] != self.n_features_:
                raise ValueError("clients disagree on the feature space")

        n_value_bins = self.max_bins - 1
        probabilities = np.linspace(0.0, 1.0, n_value_bins + 1)[1:-1]
        generator = np.random.default_rng(self.seed)

        sketches: List[List[np.ndarray]] = []
        weights: List[float] = []
        for matrix in client_matrices:
            rows = matrix.shape[0]
            if rows > self.subsample:
                sample = generator.choice(rows, size=self.subsample, replace=False)
                source = matrix[sample]
            else:
                source = matrix
            per_feature: List[np.ndarray] = []
            for j in range(self.n_features_):
                column = source[:, j].astype(np.float64)
                finite = column[np.isfinite(column)]
                if finite.size == 0:
                    per_feature.append(np.full(probabilities.size, np.nan))
                else:
                    per_feature.append(np.quantile(finite, probabilities))
            sketches.append(per_feature)
            weights.append(float(rows))

        total = float(sum(weights)) or 1.0
        self.edges_ = []
        for j in range(self.n_features_):
            stacked = np.vstack([s[j] for s in sketches])
            weight_column = np.asarray(weights, dtype=np.float64)[:, None]
            valid = np.isfinite(stacked)
            weighted = np.where(valid, stacked * weight_column, 0.0).sum(axis=0)
            denominator = np.where(valid, weight_column, 0.0).sum(axis=0)
            merged = np.where(denominator > 0, weighted / np.maximum(denominator, 1e-12), np.nan)
            merged = merged[np.isfinite(merged)]
            self.edges_.append(np.unique(np.maximum.accumulate(merged)) if merged.size else merged)

        self.n_bins_ = [int(len(e) + 2) for e in self.edges_]
        LOGGER.info(
            "federated binning fitted from %d client sketches (%.0f rows total); "
            "%d floats per client transmitted",
            len(client_matrices),
            total,
            self.n_features_ * probabilities.size,
        )
        return self

    # -- transform -----------------------------------------------------------

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Map a float matrix to ``uint8`` bin codes.

        Missing entries receive :attr:`missing_bin_`. Values outside the fitted
        range fall into the extreme value bins, so unseen magnitudes degrade
        gracefully instead of erroring.
        """
        if not self.edges_:
            raise RuntimeError("BinMapper.transform called before fit")
        X = np.asarray(X)
        if X.shape[1] != self.n_features_:
            raise ValueError(
                "expected %d features, received %d" % (self.n_features_, X.shape[1])
            )
        codes = np.empty(X.shape, dtype=np.uint8)
        for j in range(self.n_features_):
            column = X[:, j].astype(np.float64, copy=False)
            missing = ~np.isfinite(column)
            edges = self.edges_[j]
            if edges.size:
                assigned = np.searchsorted(edges, column, side="left")
            else:
                assigned = np.zeros(column.shape, dtype=np.int64)
            assigned = np.clip(assigned, 0, self.max_bins - 2)
            assigned[missing] = self.missing_bin_
            codes[:, j] = assigned.astype(np.uint8)
        return codes

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    # -- introspection -------------------------------------------------------

    def threshold(self, feature: int, bin_index: int) -> float:
        """Human-readable upper bound of a value bin, for explanations."""
        edges = self.edges_[feature]
        if bin_index >= edges.size:
            return float("inf")
        return float(edges[bin_index])

    def describe_split(self, feature_name: str, feature: int, bin_index: int) -> str:
        """Render a split as a readable predicate for the dashboard."""
        if bin_index == self.missing_bin_ - 1:
            return "%s is present" % feature_name
        return "%s <= %.4g" % (feature_name, self.threshold(feature, bin_index))

    def to_dict(self) -> Dict[str, object]:
        return {
            "max_bins": self.max_bins,
            "missing_bin": self.missing_bin_,
            "n_features": self.n_features_,
            "edges": [e.tolist() for e in self.edges_],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "BinMapper":
        mapper = cls(max_bins=int(payload["max_bins"]))
        mapper.n_features_ = int(payload["n_features"])
        mapper.edges_ = [np.asarray(e, dtype=np.float64) for e in payload["edges"]]
        mapper.n_bins_ = [int(len(e) + 2) for e in mapper.edges_]
        mapper.missing_bin_ = int(payload["missing_bin"])
        return mapper


def sketch_bytes(n_features: int, max_bins: int, n_clients: int) -> int:
    """Bytes transmitted by the federated binning handshake (float64 sketches)."""
    return int(n_features * (max_bins - 1) * 8 * n_clients)


__all__ = ["BinMapper", "MAX_SUPPORTED_BINS", "sketch_bytes"]
