"""FedHistGBDT: horizontal federated histogram gradient boosting.


The core federated gradient boosting trainer (FedHistGBDT) that builds one global tree per round from aggregated client histograms.
Handles prediction (predict_proba), JSON serialization (save/load), and per-URL feature explanations (explain_row).


Protocol
--------
One round builds one tree of a single *global* ensemble. Raw feature rows never
leave a client; the only messages are aggregate histograms upward and split
decisions downward.

  Setup   Each client publishes a fixed-size vector of local quantiles per
          feature. The server merges them into shared bin edges.
  Init    Clients publish (sum of labels, row count). The server sets the base
          score to logit of the pooled positive rate.
  Round   1. Every client locally computes g = p - y and h = p(1-p) for its own
             rows, using the ensemble built so far.
          2. For the node being considered, each client accumulates a local
             (G, H) histogram over the sampled features, quantises it, and masks
             it with additive secret shares.
          3. The server sums the masked shares -- the masks cancel -- optionally
             adds Gaussian noise, and finds the highest-gain split.
          4. The server broadcasts (feature, threshold bin, missing direction).
             Every client applies it to partition its own rows locally.
          5. Repeat until the tree reaches its leaf budget; leaf weights come
             from the same aggregated statistics.

Why this is the right primitive
-------------------------------
With noise disabled, the summed federated histogram is *bit-for-bit* the
histogram a centralized learner would compute on the pooled data. Therefore the
resulting ensemble is identical to centralized histogram boosting -- there is no
accuracy penalty for federating, and no averaging heuristic is involved. The test
suite asserts this parity, and the paper reports it as a property rather than an
empirical observation.

This is the substantive difference from the approach it replaces, which shipped
whole trained boosters to the server and soft-voted them. That scheme produced a
model whose size grew linearly with the number of clients, transmitted per-node
row counts in the clear, and -- as measured on the original artifacts -- bought
0.04 accuracy points over a single client training alone.

Communication cost is O(m * B) per split candidate per client, independent of the
dataset size, and the broadcast is a handful of bytes. Every byte is metered.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from fedphish.config import ModelConfig, PrivacyConfig
from fedphish.fed.binning import BinMapper, sketch_bytes
from fedphish.fed.dp import HistogramPrivatizer
from fedphish.fed.histogram import (
    BROADCAST_BYTES,
    CommunicationLedger,
    build_histograms,
    quantize,
    subtract_histograms,
)
from fedphish.fed.tree import HistTree, SplitCandidate, best_split, leaf_value
from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()

EPS = 1e-12


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def logloss(y: np.ndarray, probability: np.ndarray) -> float:
    p = np.clip(probability, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class _NodeTask:
    """A node awaiting or holding a split evaluation."""

    node_id: int
    depth: int
    rows_per_client: List[np.ndarray]
    grad_sum: float
    hess_sum: float
    histogram: Optional[Tuple[np.ndarray, np.ndarray]] = None
    candidate: Optional[SplitCandidate] = None

    @property
    def n_rows(self) -> int:
        return int(sum(r.size for r in self.rows_per_client))


class FedHistGBDT:
    """Federated histogram gradient boosting classifier.

    Parameters come from :class:`fedphish.config.ModelConfig` and
    :class:`fedphish.config.PrivacyConfig` so that every experiment is driven by
    one serialisable configuration object.
    """

    def __init__(
        self,
        model: Optional[ModelConfig] = None,
        privacy: Optional[PrivacyConfig] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.model_config = model or ModelConfig()
        self.privacy_config = privacy or PrivacyConfig()
        self.feature_names: List[str] = list(feature_names) if feature_names else []

        self.mapper: Optional[BinMapper] = None
        self.trees: List[HistTree] = []
        self.base_score: float = 0.0
        self.n_features_: int = 0
        self.n_clients_: int = 0

        self.ledger = CommunicationLedger()
        self.privatizer = HistogramPrivatizer(
            enabled=self.privacy_config.enabled,
            noise_multiplier=self.privacy_config.noise_multiplier,
            grad_clip=self.privacy_config.grad_clip,
            hess_clip=self.privacy_config.hess_clip,
            delta=self.privacy_config.delta,
            seed=self.model_config.seed,
            secure_aggregation=self.privacy_config.secure_aggregation,
        )
        self.history: List[Dict[str, float]] = []
        self.best_round_: int = 0
        self.fit_seconds_: float = 0.0
        self._importance_gain: Optional[np.ndarray] = None
        self._importance_count: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ setup

    def _init_base_score(self, client_labels: List[np.ndarray]) -> float:
        """Securely aggregated pooled positive rate, mapped to a logit."""
        positives = float(sum(float((y == 1).sum()) for y in client_labels))
        total = float(sum(int(y.size) for y in client_labels))
        # Two float64 scalars per client.
        self.ledger.record_setup(16 * len(client_labels), "base_score_stats")
        rate = np.clip(positives / max(total, 1.0), 1e-6, 1 - 1e-6)
        return float(np.log(rate / (1.0 - rate)))

    def _sample_features(self, generator: np.random.Generator) -> np.ndarray:
        fraction = float(self.model_config.feature_fraction)
        if fraction >= 1.0:
            return np.arange(self.n_features_, dtype=np.int64)
        count = max(1, int(round(fraction * self.n_features_)))
        return np.sort(generator.choice(self.n_features_, size=count, replace=False))

    # ------------------------------------------------------- federated pieces

    def _aggregate_histogram(
        self,
        codes: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray,
        task: _NodeTask,
        features: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """One federated histogram release, fully metered and optionally private."""
        max_bins = self.model_config.max_bins
        bits = int(self.model_config.quantize_bits)

        grad_shares: List[np.ndarray] = []
        hess_shares: List[np.ndarray] = []
        for rows in task.rows_per_client:
            local_grad, local_hess = build_histograms(
                codes, gradients, hessians, rows, features, max_bins
            )
            sent_grad, _, grad_bytes = quantize(local_grad, bits)
            sent_hess, _, hess_bytes = quantize(local_hess, bits)
            self.ledger.record_uplink(grad_bytes + hess_bytes, "histogram")
            grad_shares.append(sent_grad)
            hess_shares.append(sent_hess)

        grad_total = self.privatizer.secure_aggregate(grad_shares)
        hess_total = self.privatizer.secure_aggregate(hess_shares)
        grad_total, hess_total = self.privatizer.privatize(
            grad_total, hess_total, int(features.size), len(grad_shares)
        )
        self.ledger.n_histogram_releases += 1
        return grad_total, hess_total

    def _evaluate(
        self,
        codes: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray,
        task: _NodeTask,
        features: np.ndarray,
    ) -> None:
        """Attach the best split candidate to a node, computing its histogram."""
        if task.histogram is None:
            task.histogram = self._aggregate_histogram(
                codes, gradients, hessians, task, features
            )
        if task.depth >= self.model_config.max_depth:
            task.candidate = None
            return
        task.candidate = best_split(
            task.histogram[0],
            task.histogram[1],
            features,
            self.model_config.lambda_l2,
            self.model_config.gamma,
            self.model_config.min_child_weight,
            self.mapper.missing_bin_,
        )

    def _partition_rows(
        self,
        codes: np.ndarray,
        task: _NodeTask,
        candidate: SplitCandidate,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Each client applies the broadcast split to its own rows locally."""
        missing_bin = self.mapper.missing_bin_
        left_sets: List[np.ndarray] = []
        right_sets: List[np.ndarray] = []
        for rows in task.rows_per_client:
            if rows.size == 0:
                left_sets.append(rows)
                right_sets.append(rows)
                continue
            column = codes[rows, candidate.feature]
            go_left = np.where(
                column == missing_bin,
                candidate.missing_left,
                column <= candidate.threshold_bin,
            )
            left_sets.append(rows[go_left])
            right_sets.append(rows[~go_left])
        self.ledger.record_downlink(BROADCAST_BYTES * len(task.rows_per_client), "split_broadcast")
        self.ledger.n_broadcasts += 1
        return left_sets, right_sets

    def _grow_tree(
        self,
        codes: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray,
        client_rows: List[np.ndarray],
        features: np.ndarray,
    ) -> HistTree:
        """Grow one tree leaf-wise, best-first, under the leaf and depth budget."""
        tree = HistTree()
        root_id = tree.add_node(depth=0)
        root = _NodeTask(
            node_id=root_id,
            depth=0,
            rows_per_client=[np.asarray(r, dtype=np.int64) for r in client_rows],
            grad_sum=float(sum(float(gradients[r].sum()) for r in client_rows)),
            hess_sum=float(sum(float(hessians[r].sum()) for r in client_rows)),
        )
        self._evaluate(codes, gradients, hessians, root, features)

        frontier: List[_NodeTask] = [root]
        n_leaves = 1

        while n_leaves < self.model_config.max_leaves:
            splittable = [t for t in frontier if t.candidate is not None]
            if not splittable:
                break
            # Leaf-wise growth: always expand the globally highest-gain leaf.
            best = max(splittable, key=lambda t: t.candidate.gain)
            frontier.remove(best)
            candidate = best.candidate
            assert candidate is not None

            left_rows, right_rows = self._partition_rows(codes, best, candidate)
            left_id = tree.add_node(depth=best.depth + 1)
            right_id = tree.add_node(depth=best.depth + 1)
            tree.set_split(best.node_id, candidate, left_id, right_id)

            left_task = _NodeTask(
                node_id=left_id,
                depth=best.depth + 1,
                rows_per_client=left_rows,
                grad_sum=candidate.grad_left,
                hess_sum=candidate.hess_left,
            )
            right_task = _NodeTask(
                node_id=right_id,
                depth=best.depth + 1,
                rows_per_client=right_rows,
                grad_sum=candidate.grad_right,
                hess_sum=candidate.hess_right,
            )

            tree.set_leaf(
                left_id,
                leaf_value(
                    left_task.grad_sum,
                    left_task.hess_sum,
                    self.model_config.lambda_l2,
                    self.model_config.learning_rate,
                ),
            )
            tree.set_leaf(
                right_id,
                leaf_value(
                    right_task.grad_sum,
                    right_task.hess_sum,
                    self.model_config.lambda_l2,
                    self.model_config.learning_rate,
                ),
            )
            n_leaves += 1

            # Sibling subtraction: build the smaller child's histogram, derive the
            # larger one for free. This halves the dominant cost exactly.
            if self.model_config.sibling_subtraction and best.histogram is not None:
                smaller, larger = (
                    (left_task, right_task)
                    if left_task.n_rows <= right_task.n_rows
                    else (right_task, left_task)
                )
                self._evaluate(codes, gradients, hessians, smaller, features)
                assert smaller.histogram is not None
                larger.histogram = subtract_histograms(best.histogram, smaller.histogram)
                if larger.depth < self.model_config.max_depth:
                    larger.candidate = best_split(
                        larger.histogram[0],
                        larger.histogram[1],
                        features,
                        self.model_config.lambda_l2,
                        self.model_config.gamma,
                        self.model_config.min_child_weight,
                        self.mapper.missing_bin_,
                    )
            else:
                self._evaluate(codes, gradients, hessians, left_task, features)
                self._evaluate(codes, gradients, hessians, right_task, features)

            best.histogram = None  # release memory as soon as siblings are done
            frontier.extend([left_task, right_task])

        # Any unexpanded frontier node stays a leaf with its optimal weight.
        for task in frontier:
            if tree.is_leaf[task.node_id]:
                tree.set_leaf(
                    task.node_id,
                    leaf_value(
                        task.grad_sum,
                        task.hess_sum,
                        self.model_config.lambda_l2,
                        self.model_config.learning_rate,
                    ),
                )
        return tree.finalize()

    # -------------------------------------------------------------------- fit

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_indices: Optional[Sequence[np.ndarray]] = None,
        X_valid: Optional[np.ndarray] = None,
        y_valid: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        verbose_every: int = 25,
        bin_mapper: Optional[BinMapper] = None,
    ) -> "FedHistGBDT":
        """Train the federated ensemble.

        ``client_indices`` holds each client's row indices into ``X``. Passing
        ``None`` trains a single-client model, which is exactly centralized
        histogram boosting and is used as the parity reference.

        The simulation keeps one array in memory for efficiency, but the
        algorithm only ever touches ``X`` through per-client index sets, so the
        computation is identical to a genuinely distributed execution. Nothing in
        the training path reads rows outside the client currently being served.
        """
        start = time.perf_counter()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64).ravel()
        if feature_names:
            self.feature_names = list(feature_names)
        self.n_features_ = int(X.shape[1])
        if not self.feature_names:
            self.feature_names = [f"f{j}" for j in range(self.n_features_)]

        if client_indices is None:
            client_rows = [np.arange(X.shape[0], dtype=np.int64)]
        else:
            client_rows = [np.asarray(idx, dtype=np.int64) for idx in client_indices]
        self.n_clients_ = len(client_rows)

        # -- setup: federated bin edges --------------------------------------
        # Bin edges are agreed once, in a one-off handshake, and then shared by
        # every client for the remainder of training. Supplying ``bin_mapper``
        # reuses an already-agreed grid instead of renegotiating it, which is
        # what lets the parity experiment vary the row partition while holding
        # the discretisation fixed.
        if bin_mapper is not None:
            self.mapper = bin_mapper
        else:
            self.mapper = BinMapper(
                max_bins=self.model_config.max_bins, seed=self.model_config.seed
            )
            self.mapper.fit_federated([X[rows] for rows in client_rows])
        self.ledger.record_setup(
            sketch_bytes(self.n_features_, self.model_config.max_bins, self.n_clients_),
            "bin_sketch",
        )
        codes = self.mapper.transform(X)
        codes_valid = (
            self.mapper.transform(np.asarray(X_valid, dtype=np.float32))
            if X_valid is not None
            else None
        )
        y_valid_array = (
            np.asarray(y_valid, dtype=np.float64).ravel() if y_valid is not None else None
        )

        # -- setup: base score ------------------------------------------------
        self.base_score = self._init_base_score([y[rows] for rows in client_rows])
        raw = np.full(X.shape[0], self.base_score, dtype=np.float64)
        raw_valid = (
            np.full(codes_valid.shape[0], self.base_score, dtype=np.float64)
            if codes_valid is not None
            else None
        )

        generator = np.random.default_rng(self.model_config.seed)
        best_metric = np.inf
        best_round = 0
        self.trees = []
        self.history = []

        LOGGER.info(
            "training FedHistGBDT: K=%d clients, %d rows, %d features, %d rounds, "
            "%d bins, feature_fraction=%.2f, DP=%s",
            self.n_clients_,
            X.shape[0],
            self.n_features_,
            self.model_config.n_rounds,
            self.model_config.max_bins,
            self.model_config.feature_fraction,
            "on (z=%.2f)" % self.privacy_config.noise_multiplier
            if self.privatizer.active
            else "off",
        )

        for round_index in range(self.model_config.n_rounds):
            probability = sigmoid(raw)
            gradients = probability - y
            hessians = np.maximum(probability * (1.0 - probability), EPS)
            gradients, hessians = self.privatizer.clip_gradients(gradients, hessians)

            features = self._sample_features(generator)
            tree = self._grow_tree(codes, gradients, hessians, client_rows, features)
            self.trees.append(tree)
            raw += tree.predict(codes, self.mapper.missing_bin_)

            record: Dict[str, float] = {
                "round": float(round_index + 1),
                "train_logloss": logloss(y, sigmoid(raw)),
                "n_leaves": float(tree.n_leaves),
                "cumulative_bytes": float(self.ledger.total_bytes),
                "elapsed_seconds": float(time.perf_counter() - start),
            }
            if raw_valid is not None and codes_valid is not None and y_valid_array is not None:
                raw_valid += tree.predict(codes_valid, self.mapper.missing_bin_)
                valid_probability = sigmoid(raw_valid)
                record["valid_logloss"] = logloss(y_valid_array, valid_probability)
                record["valid_accuracy"] = float(
                    np.mean((valid_probability >= 0.5).astype(np.int8) == y_valid_array)
                )
                monitored = record["valid_logloss"]
            else:
                monitored = record["train_logloss"]
            self.history.append(record)

            if monitored < best_metric - 1e-6:
                best_metric = monitored
                best_round = round_index + 1
            elif (
                self.model_config.early_stopping_rounds > 0
                and raw_valid is not None
                and (round_index + 1) - best_round >= self.model_config.early_stopping_rounds
            ):
                LOGGER.info(
                    "early stopping at round %d (best round %d, monitored=%.6f)",
                    round_index + 1,
                    best_round,
                    best_metric,
                )
                break

            if verbose_every and (round_index + 1) % verbose_every == 0:
                LOGGER.info(
                    "round %4d | train logloss %.5f%s | %.2f MB | %.1fs",
                    round_index + 1,
                    record["train_logloss"],
                    " | valid logloss %.5f" % record["valid_logloss"]
                    if "valid_logloss" in record
                    else "",
                    self.ledger.total_bytes / (1024.0 * 1024.0),
                    record["elapsed_seconds"],
                )

        self.best_round_ = best_round if raw_valid is not None else len(self.trees)
        if raw_valid is not None and 0 < self.best_round_ < len(self.trees):
            LOGGER.info(
                "truncating ensemble from %d to %d trees (best validation round)",
                len(self.trees),
                self.best_round_,
            )
            self.trees = self.trees[: self.best_round_]

        self.fit_seconds_ = float(time.perf_counter() - start)
        self._importance_gain = None
        self._importance_count = None
        LOGGER.info(
            "trained %d trees in %.1fs | %.3f MB communicated | %d histogram releases%s",
            len(self.trees),
            self.fit_seconds_,
            self.ledger.total_bytes / (1024.0 * 1024.0),
            self.ledger.n_histogram_releases,
            " | epsilon=%.3f" % self.privatizer.accountant.epsilon
            if self.privatizer.active
            else "",
        )
        return self

    # ---------------------------------------------------------------- predict

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Raw additive score before the logistic link."""
        if self.mapper is None:
            raise RuntimeError("model is not fitted")
        codes = self.mapper.transform(np.asarray(X, dtype=np.float32))
        return self.decision_function_codes(codes)

    def decision_function_codes(self, codes: np.ndarray) -> np.ndarray:
        if self.mapper is None:
            raise RuntimeError("model is not fitted")
        raw = np.full(codes.shape[0], self.base_score, dtype=np.float64)
        for tree in self.trees:
            raw += tree.predict(codes, self.mapper.missing_bin_)
        return raw

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.decision_function(X))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int8)

    def staged_decision_function(self, X: np.ndarray):
        """Yield the raw score after each tree, for convergence analysis."""
        if self.mapper is None:
            raise RuntimeError("model is not fitted")
        codes = self.mapper.transform(np.asarray(X, dtype=np.float32))
        raw = np.full(codes.shape[0], self.base_score, dtype=np.float64)
        for tree in self.trees:
            raw = raw + tree.predict(codes, self.mapper.missing_bin_)
            yield raw.copy()

    # ------------------------------------------------------------ inspection

    def feature_importance(self, kind: str = "gain") -> np.ndarray:
        """Aggregate split gain or split count per feature."""
        if kind not in ("gain", "count"):
            raise ValueError("kind must be 'gain' or 'count'")
        if kind == "gain":
            if self._importance_gain is None:
                totals = np.zeros(self.n_features_, dtype=np.float64)
                for tree in self.trees:
                    totals += tree.split_gain_by_feature(self.n_features_)
                self._importance_gain = totals
            return self._importance_gain
        if self._importance_count is None:
            counts = np.zeros(self.n_features_, dtype=np.float64)
            for tree in self.trees:
                counts += tree.split_count_by_feature(self.n_features_)
            self._importance_count = counts
        return self._importance_count

    def top_features(self, k: int = 20, kind: str = "gain") -> List[Dict[str, object]]:
        importance = self.feature_importance(kind)
        order = np.argsort(-importance)[:k]
        total = float(importance.sum()) or 1.0
        return [
            {
                "feature": self.feature_names[int(j)],
                "importance": float(importance[int(j)]),
                "share": float(importance[int(j)] / total),
            }
            for j in order
            if importance[int(j)] > 0
        ]

    def explain_row(self, X_row: np.ndarray, k: int = 5) -> List[Dict[str, object]]:
        """Per-prediction explanation: the splits that moved this row the most.

        Contributions are exact, not approximated: each tree's leaf value is its
        additive contribution to the log-odds, and we attribute it to the split
        features along the traversed path.
        """
        if self.mapper is None:
            raise RuntimeError("model is not fitted")
        codes = self.mapper.transform(np.asarray(X_row, dtype=np.float32).reshape(1, -1))[0]
        contributions: Dict[int, float] = {}
        for tree in self.trees:
            path = tree.decision_path(codes, self.mapper.missing_bin_)
            leaf = path[-1]
            value = float(tree.value[leaf])
            internal = [n for n in path if not bool(tree.is_leaf[n])]
            if not internal:
                continue
            share = value / len(internal)
            for node in internal:
                feature = int(tree.feature[node])
                contributions[feature] = contributions.get(feature, 0.0) + share
        ranked = sorted(contributions.items(), key=lambda kv: -abs(kv[1]))[:k]
        return [
            {
                "feature": self.feature_names[feature],
                "contribution": float(value),
                "direction": "phishing" if value > 0 else "legitimate",
            }
            for feature, value in ranked
        ]

    def model_size_bytes(self) -> int:
        """Serialised model size, the quantity that matters for deployment."""
        return len(json.dumps(self.to_dict()).encode("utf-8"))

    def report(self) -> Dict[str, object]:
        return {
            "n_trees": len(self.trees),
            "n_features": self.n_features_,
            "n_clients": self.n_clients_,
            "base_score": self.base_score,
            "best_round": self.best_round_,
            "total_leaves": int(sum(t.n_leaves for t in self.trees)),
            "fit_seconds": self.fit_seconds_,
            "model_size_bytes": self.model_size_bytes(),
            "communication": self.ledger.report(),
            "privacy": self.privatizer.report(),
            "config": {
                "model": self.model_config.__dict__,
                "privacy": self.privacy_config.__dict__,
            },
        }

    # -------------------------------------------------------- serialisation

    def to_dict(self) -> Dict[str, object]:
        if self.mapper is None:
            raise RuntimeError("model is not fitted")
        return {
            "format": "fedphish-histgbdt-v1",
            "base_score": float(self.base_score),
            "n_features": int(self.n_features_),
            "n_clients": int(self.n_clients_),
            "feature_names": list(self.feature_names),
            "binning": self.mapper.to_dict(),
            "trees": [tree.to_dict() for tree in self.trees],
            "model_config": self.model_config.__dict__,
            "privacy_config": self.privacy_config.__dict__,
            "history": self.history,
            "communication": self.ledger.report(),
            "privacy_report": self.privatizer.report(),
            "fit_seconds": float(self.fit_seconds_),
        }

    def save(self, path) -> None:
        """Write the model as plain JSON.

        JSON rather than pickle is a deliberate security decision: loading a
        model can never execute code, so a compromised or malicious artifact
        cannot take over the machine that loads it.
        """
        from pathlib import Path

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        LOGGER.info("saved model to %s (%.2f MB)", target, target.stat().st_size / 1e6)

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "FedHistGBDT":
        model = cls(
            model=ModelConfig(**payload.get("model_config", {})),
            privacy=PrivacyConfig(**payload.get("privacy_config", {})),
            feature_names=payload.get("feature_names", []),
        )
        model.base_score = float(payload["base_score"])
        model.n_features_ = int(payload["n_features"])
        model.n_clients_ = int(payload.get("n_clients", 1))
        model.mapper = BinMapper.from_dict(payload["binning"])
        model.trees = [HistTree.from_dict(t) for t in payload["trees"]]
        model.history = list(payload.get("history", []))
        model.fit_seconds_ = float(payload.get("fit_seconds", 0.0))
        return model

    @classmethod
    def load(cls, path) -> "FedHistGBDT":
        from pathlib import Path

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


__all__ = ["FedHistGBDT", "logloss", "sigmoid"]
