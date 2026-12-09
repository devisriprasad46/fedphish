"""Histogram decision tree: split scoring, structure and vectorised inference.


Implements HistTree structures, split-gain calculation (best_split), and optimal leaf weight formulas.
Evaluates which (feature, bin) split maximizes gain from the server's aggregated histograms.


This module holds the *tree mathematics*; :mod:`fedphish.fed.fedhistgbdt` holds
the federated protocol that feeds it. Keeping them apart is what makes the
central claim testable: the same :func:`best_split` runs on a centrally computed
histogram and on a securely summed federated histogram, so federated and
centralized training are provably identical when noise is disabled. The test
suite asserts exactly that.

Split scoring follows the standard second-order objective. For a node with
gradient sum ``G`` and hessian sum ``H`` the optimal leaf weight is
``w = -G / (H + lambda)`` and the node's structure score is ``G^2 / (H + lambda)``.
A candidate split scores

    gain = 0.5 * [ GL^2/(HL+lambda) + GR^2/(HR+lambda) - G^2/(H+lambda) ] - gamma

Missing values
--------------
Missing entries occupy their own histogram bin, so for every threshold we score
*two* variants -- missing routed left and missing routed right -- and keep the
better one. The direction is stored per node and applied identically at serving
time. This is why the shipped Tier-0 model behaves sensibly when network features
are unavailable: absence is a value the tree was trained to interpret, not an
out-of-distribution zero.

Regularisation by hessian mass only
-----------------------------------
Growth is constrained by ``min_child_weight`` (a child's hessian mass) and never
by a raw row count. This is deliberate. Row counts per node are exactly the
quantity a membership-inference adversary wants, and the original project shipped
them in the clear as ``leaf_count`` and ``internal_count`` on every node of every
booster it broadcast. Constraining on hessian mass keeps the same statistical
effect while transmitting nothing that is not already covered by the differential
privacy analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SplitCandidate:
    """A scored split proposal."""

    gain: float
    feature: int
    threshold_bin: int
    missing_left: bool
    grad_left: float
    hess_left: float
    grad_right: float
    hess_right: float

    def as_dict(self) -> Dict[str, object]:
        return {
            "gain": float(self.gain),
            "feature": int(self.feature),
            "threshold_bin": int(self.threshold_bin),
            "missing_left": bool(self.missing_left),
        }


def structure_score(grad: float, hess: float, lambda_l2: float) -> float:
    """``G^2 / (H + lambda)``, the second-order structure score of a node."""
    return float(grad * grad / (hess + lambda_l2))


def leaf_value(
    grad: float,
    hess: float,
    lambda_l2: float,
    learning_rate: float,
    max_delta_step: float = 1.0,
) -> float:
    """Shrunken optimal leaf weight, clipped for numerical stability.

    Clipping matters under differential privacy: a noisy hessian can be close to
    zero, which would otherwise produce an unbounded leaf weight and destroy the
    ensemble. ``max_delta_step`` bounds the damage without biasing the
    non-private case, where the bound is essentially never active.
    """
    raw = -grad / (hess + lambda_l2)
    raw = float(np.clip(raw, -max_delta_step, max_delta_step))
    return raw * learning_rate


def best_split(
    grad_hist: np.ndarray,
    hess_hist: np.ndarray,
    features: Sequence[int],
    lambda_l2: float,
    gamma: float,
    min_child_weight: float,
    missing_bin: int,
) -> Optional[SplitCandidate]:
    """Return the highest-gain split in an aggregated histogram, or ``None``.

    ``grad_hist`` and ``hess_hist`` are ``(len(features), max_bins)`` arrays whose
    last column is the missing-value bin. The whole search is vectorised over
    features and thresholds simultaneously.
    """
    if grad_hist.ndim != 2 or grad_hist.shape != hess_hist.shape:
        raise ValueError("gradient and hessian histograms must share a shape")
    n_features, max_bins = grad_hist.shape
    if n_features == 0 or max_bins < 3:
        return None
    if missing_bin != max_bins - 1:
        raise ValueError("missing bin must be the final column")

    grad_values = grad_hist[:, :missing_bin]
    hess_values = hess_hist[:, :missing_bin]
    grad_missing = grad_hist[:, missing_bin][:, None]
    hess_missing = hess_hist[:, missing_bin][:, None]

    cum_grad = np.cumsum(grad_values, axis=1)
    cum_hess = np.cumsum(hess_values, axis=1)

    total_grad_values = cum_grad[:, -1][:, None]
    total_hess_values = cum_hess[:, -1][:, None]
    total_grad = total_grad_values + grad_missing
    total_hess = total_hess_values + hess_missing

    # Candidate thresholds: everything except the final value bin, which would
    # leave the right child empty.
    left_grad_base = cum_grad[:, :-1]
    left_hess_base = cum_hess[:, :-1]
    right_grad_base = total_grad_values - left_grad_base
    right_hess_base = total_hess_values - left_hess_base

    parent_score = (total_grad**2) / (total_hess + lambda_l2)

    def score(left_grad, left_hess, right_grad, right_hess):
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = 0.5 * (
                (left_grad**2) / (left_hess + lambda_l2)
                + (right_grad**2) / (right_hess + lambda_l2)
                - parent_score
            ) - gamma
        viable = (left_hess >= min_child_weight) & (right_hess >= min_child_weight)
        return np.where(viable & np.isfinite(gain), gain, -np.inf)

    gain_missing_left = score(
        left_grad_base + grad_missing,
        left_hess_base + hess_missing,
        right_grad_base,
        right_hess_base,
    )
    gain_missing_right = score(
        left_grad_base,
        left_hess_base,
        right_grad_base + grad_missing,
        right_hess_base + hess_missing,
    )

    stacked = np.stack([gain_missing_left, gain_missing_right], axis=0)
    flat_index = int(np.argmax(stacked))
    direction, feature_position, threshold = np.unravel_index(flat_index, stacked.shape)
    best_gain = float(stacked[direction, feature_position, threshold])
    if not np.isfinite(best_gain) or best_gain <= 0.0:
        return None

    missing_left = direction == 0
    left_grad = float(left_grad_base[feature_position, threshold])
    left_hess = float(left_hess_base[feature_position, threshold])
    right_grad = float(right_grad_base[feature_position, threshold])
    right_hess = float(right_hess_base[feature_position, threshold])
    if missing_left:
        left_grad += float(grad_missing[feature_position, 0])
        left_hess += float(hess_missing[feature_position, 0])
    else:
        right_grad += float(grad_missing[feature_position, 0])
        right_hess += float(hess_missing[feature_position, 0])

    return SplitCandidate(
        gain=best_gain,
        feature=int(features[int(feature_position)]),
        threshold_bin=int(threshold),
        missing_left=bool(missing_left),
        grad_left=left_grad,
        hess_left=left_hess,
        grad_right=right_grad,
        hess_right=right_hess,
    )


class HistTree:
    """A single histogram decision tree in flat-array form.

    Flat arrays keep inference vectorised and serialisation trivial (plain JSON
    lists), which is why no pickle is needed anywhere in this project. That is
    both a portability win and a security win: the original server executed
    ``joblib.load`` on client-uploaded files, which is arbitrary code execution.
    """

    __slots__ = (
        "feature",
        "threshold_bin",
        "missing_left",
        "left",
        "right",
        "value",
        "is_leaf",
        "gain",
        "depth",
        "n_nodes",
    )

    def __init__(self) -> None:
        self.feature: List[int] = []
        self.threshold_bin: List[int] = []
        self.missing_left: List[bool] = []
        self.left: List[int] = []
        self.right: List[int] = []
        self.value: List[float] = []
        self.is_leaf: List[bool] = []
        self.gain: List[float] = []
        self.depth: List[int] = []
        self.n_nodes: int = 0

    # -- construction --------------------------------------------------------

    def add_node(self, depth: int) -> int:
        """Append a placeholder leaf and return its id."""
        self.feature.append(-1)
        self.threshold_bin.append(-1)
        self.missing_left.append(True)
        self.left.append(-1)
        self.right.append(-1)
        self.value.append(0.0)
        self.is_leaf.append(True)
        self.gain.append(0.0)
        self.depth.append(int(depth))
        self.n_nodes += 1
        return self.n_nodes - 1

    def set_leaf(self, node: int, value: float) -> None:
        self.is_leaf[node] = True
        self.value[node] = float(value)
        self.feature[node] = -1

    def set_split(
        self,
        node: int,
        candidate: SplitCandidate,
        left_child: int,
        right_child: int,
    ) -> None:
        self.is_leaf[node] = False
        self.feature[node] = int(candidate.feature)
        self.threshold_bin[node] = int(candidate.threshold_bin)
        self.missing_left[node] = bool(candidate.missing_left)
        self.left[node] = int(left_child)
        self.right[node] = int(right_child)
        self.gain[node] = float(candidate.gain)
        self.value[node] = 0.0

    def finalize(self) -> "HistTree":
        """Freeze python lists into typed arrays for fast inference."""
        self.feature = np.asarray(self.feature, dtype=np.int32)
        self.threshold_bin = np.asarray(self.threshold_bin, dtype=np.int32)
        self.missing_left = np.asarray(self.missing_left, dtype=bool)
        self.left = np.asarray(self.left, dtype=np.int32)
        self.right = np.asarray(self.right, dtype=np.int32)
        self.value = np.asarray(self.value, dtype=np.float64)
        self.is_leaf = np.asarray(self.is_leaf, dtype=bool)
        self.gain = np.asarray(self.gain, dtype=np.float64)
        self.depth = np.asarray(self.depth, dtype=np.int32)
        return self

    # -- inference -----------------------------------------------------------

    def apply(self, codes: np.ndarray, missing_bin: int) -> np.ndarray:
        """Return the leaf id reached by every row."""
        n_rows = codes.shape[0]
        node = np.zeros(n_rows, dtype=np.int32)
        max_depth = int(self.depth.max()) if len(self.depth) else 0
        for _ in range(max_depth + 2):
            internal = ~self.is_leaf[node]
            if not internal.any():
                break
            rows = np.flatnonzero(internal)
            current = node[rows]
            feature = self.feature[current]
            code = codes[rows, feature]
            threshold = self.threshold_bin[current]
            go_left = np.where(
                code == missing_bin,
                self.missing_left[current],
                code <= threshold,
            )
            node[rows] = np.where(go_left, self.left[current], self.right[current])
        return node

    def predict(self, codes: np.ndarray, missing_bin: int) -> np.ndarray:
        """Return the additive contribution of this tree for every row."""
        return self.value[self.apply(codes, missing_bin)]

    # -- introspection -------------------------------------------------------

    @property
    def n_leaves(self) -> int:
        return int(np.count_nonzero(self.is_leaf))

    @property
    def n_splits(self) -> int:
        return int(np.count_nonzero(~self.is_leaf))

    def split_gain_by_feature(self, n_features: int) -> np.ndarray:
        """Total gain attributable to each feature, for importance reporting."""
        totals = np.zeros(n_features, dtype=np.float64)
        internal = np.flatnonzero(~self.is_leaf)
        for node in internal:
            totals[int(self.feature[node])] += float(self.gain[node])
        return totals

    def split_count_by_feature(self, n_features: int) -> np.ndarray:
        counts = np.zeros(n_features, dtype=np.int64)
        internal = np.flatnonzero(~self.is_leaf)
        for node in internal:
            counts[int(self.feature[node])] += 1
        return counts

    def decision_path(self, codes_row: np.ndarray, missing_bin: int) -> List[int]:
        """Nodes visited by a single row, used by the dashboard explanations."""
        path = [0]
        node = 0
        while not bool(self.is_leaf[node]):
            feature = int(self.feature[node])
            code = int(codes_row[feature])
            if code == missing_bin:
                go_left = bool(self.missing_left[node])
            else:
                go_left = code <= int(self.threshold_bin[node])
            node = int(self.left[node]) if go_left else int(self.right[node])
            path.append(node)
        return path

    # -- serialisation -------------------------------------------------------

    def to_dict(self) -> Dict[str, object]:
        return {
            "feature": np.asarray(self.feature).tolist(),
            "threshold_bin": np.asarray(self.threshold_bin).tolist(),
            "missing_left": np.asarray(self.missing_left).astype(int).tolist(),
            "left": np.asarray(self.left).tolist(),
            "right": np.asarray(self.right).tolist(),
            "value": np.asarray(self.value).tolist(),
            "is_leaf": np.asarray(self.is_leaf).astype(int).tolist(),
            "gain": np.asarray(self.gain).tolist(),
            "depth": np.asarray(self.depth).tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "HistTree":
        tree = cls()
        tree.feature = np.asarray(payload["feature"], dtype=np.int32)
        tree.threshold_bin = np.asarray(payload["threshold_bin"], dtype=np.int32)
        tree.missing_left = np.asarray(payload["missing_left"], dtype=bool)
        tree.left = np.asarray(payload["left"], dtype=np.int32)
        tree.right = np.asarray(payload["right"], dtype=np.int32)
        tree.value = np.asarray(payload["value"], dtype=np.float64)
        tree.is_leaf = np.asarray(payload["is_leaf"], dtype=bool)
        tree.gain = np.asarray(payload["gain"], dtype=np.float64)
        tree.depth = np.asarray(payload["depth"], dtype=np.int32)
        tree.n_nodes = int(tree.feature.size)
        return tree


__all__ = [
    "HistTree",
    "SplitCandidate",
    "best_split",
    "leaf_value",
    "structure_score",
]
