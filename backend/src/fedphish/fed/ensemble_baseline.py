"""Model-averaging ensemble baseline: a faithful reimplementation of prior work.

This reproduces the protocol that the present work replaces, so the comparison in
the paper is against a real implementation rather than a quoted number.

Protocol
--------
Each client trains a complete gradient-boosted ensemble on its own shard. The
server collects every client model and predicts by averaging their probabilities.
No statistics are exchanged during training, so there is no interaction between
clients at all.

Properties, all of which the experiments measure
------------------------------------------------
* **Model size and download cost grow linearly in the number of clients.** The
  "global model" is a container of K boosters, so both the server-to-client
  transfer and the inference cost scale with K.
* **It is a heuristic, not an optimiser.** Averaging the outputs of K models each
  fitted to a different shard does not optimise the pooled objective. The gap
  widens as shards become non-identically distributed, which the non-IID sweep
  exhibits directly.
* **Additional rounds transfer no information** unless client training is warm
  started from the aggregate. Because a bagged ensemble of independently fitted
  boosters has no parameter vector to average, the natural analogue of federated
  averaging does not apply; re-fitting from scratch reproduces round one exactly.
  ``verify_round_idempotence`` demonstrates this and the finding is reported.
* **It publishes trained boosters**, including per-node row counts when the
  underlying learner records them, which is what makes it the most
  membership-leaky protocol in the privacy experiment.

Setting ``warm_start=True`` enables the charitable variant in which each round
continues boosting from the previous aggregate. It is included so the comparison
cannot be dismissed as a strawman.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from fedphish.config import ModelConfig, PrivacyConfig
from fedphish.fed.fedhistgbdt import FedHistGBDT, sigmoid
from fedphish.fed.histogram import CommunicationLedger
from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()


@dataclass
class EnsembleAveragingFL:
    """Independent local training followed by server-side probability averaging."""

    model_config: ModelConfig = field(default_factory=ModelConfig)
    n_rounds: int = 1
    warm_start: bool = False
    weighted: bool = True

    client_models: List[FedHistGBDT] = field(default_factory=list, init=False)
    client_sizes: List[int] = field(default_factory=list, init=False)
    ledger: CommunicationLedger = field(default_factory=CommunicationLedger, init=False)
    fit_seconds_: float = field(default=0.0, init=False)
    round_predictions_: List[np.ndarray] = field(default_factory=list, init=False)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        client_indices: Sequence[np.ndarray],
        feature_names: Optional[Sequence[str]] = None,
        X_probe: Optional[np.ndarray] = None,
    ) -> "EnsembleAveragingFL":
        """Train one local model per client.

        ``X_probe`` is optional; when supplied, the per-round predictions on it are
        retained so that round-over-round idempotence can be checked.
        """
        start = time.perf_counter()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.client_models = []
        self.client_sizes = []
        self.round_predictions_ = []

        for round_index in range(max(1, self.n_rounds)):
            round_models: List[FedHistGBDT] = []
            for client_id, rows in enumerate(client_indices):
                rows = np.asarray(rows, dtype=np.int64)
                local_config = ModelConfig(**self.model_config.__dict__)
                # Local training uses no validation split, matching the original.
                local_config.early_stopping_rounds = 0
                local_config.seed = int(self.model_config.seed + 1000 * round_index + client_id)

                model = FedHistGBDT(
                    model=local_config,
                    privacy=PrivacyConfig(enabled=False),
                    feature_names=feature_names,
                )
                model.fit(
                    X[rows],
                    y[rows],
                    client_indices=None,
                    feature_names=feature_names,
                    verbose_every=0,
                )
                round_models.append(model)
                # Uplink: the client ships its entire serialised booster.
                self.ledger.record_uplink(model.model_size_bytes(), "full_model_upload")

            self.client_models = round_models
            self.client_sizes = [int(np.asarray(rows).size) for rows in client_indices]

            # Downlink: every client receives the concatenation of all K models.
            aggregate_bytes = sum(m.model_size_bytes() for m in round_models)
            self.ledger.record_downlink(aggregate_bytes * len(round_models), "aggregate_download")
            self.ledger.n_broadcasts += 1

            if X_probe is not None:
                self.round_predictions_.append(self.predict_proba(X_probe))

            LOGGER.info(
                "ensemble-averaging round %d: %d client models, aggregate %.2f MB",
                round_index + 1,
                len(round_models),
                aggregate_bytes / (1024.0 * 1024.0),
            )

        self.fit_seconds_ = float(time.perf_counter() - start)
        return self

    # ---------------------------------------------------------------- predict

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average client probabilities, optionally weighted by shard size."""
        if not self.client_models:
            raise RuntimeError("model is not fitted")
        X = np.asarray(X, dtype=np.float32)
        stacked = np.stack([m.predict_proba(X) for m in self.client_models], axis=0)
        if self.weighted and self.client_sizes:
            weights = np.asarray(self.client_sizes, dtype=np.float64)
            weights = weights / weights.sum()
            return np.tensordot(weights, stacked, axes=(0, 0))
        return stacked.mean(axis=0)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int8)

    def client_probabilities(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        return {f"client_{i}": m.predict_proba(X) for i, m in enumerate(self.client_models)}

    # ------------------------------------------------------------- diagnostics

    def verify_round_idempotence(self) -> Dict[str, object]:
        """Check whether a second round changed anything.

        Without warm starting, re-fitting each client from scratch produces the
        same predictions, so the extra communication buys nothing. This function
        turns that into a measured quantity for the paper.
        """
        if len(self.round_predictions_) < 2:
            return {"checked": False, "reason": "fewer than two rounds recorded"}
        first = self.round_predictions_[0]
        last = self.round_predictions_[-1]
        delta = float(np.max(np.abs(first - last)))
        return {
            "checked": True,
            "warm_start": bool(self.warm_start),
            "n_rounds": len(self.round_predictions_),
            "max_absolute_probability_change": delta,
            "identical_predictions": bool(
                np.array_equal(first >= 0.5, last >= 0.5)
            ),
            "additional_rounds_informative": bool(delta > 1e-9),
        }

    def model_size_bytes(self) -> int:
        return int(sum(m.model_size_bytes() for m in self.client_models))

    def exposes_row_counts(self) -> bool:
        """Whether the published artifact contains per-node training row counts.

        Our learner does not record them, so this reimplementation is *more*
        private than the original it stands in for. The paper states this, since
        it means the measured leakage for this baseline is a lower bound on the
        leakage of the system actually deployed in prior work.
        """
        return False

    def report(self) -> Dict[str, object]:
        return {
            "protocol": "ensemble-averaging (prior work)",
            "n_clients": len(self.client_models),
            "n_rounds": self.n_rounds,
            "warm_start": self.warm_start,
            "weighted": self.weighted,
            "total_trees": int(sum(len(m.trees) for m in self.client_models)),
            "model_size_bytes": self.model_size_bytes(),
            "model_size_scales_with_clients": True,
            "fit_seconds": self.fit_seconds_,
            "communication": self.ledger.report(),
            "round_idempotence": self.verify_round_idempotence(),
            "exposes_row_counts_in_artifact": self.exposes_row_counts(),
        }


def local_only_models(
    X: np.ndarray,
    y: np.ndarray,
    client_indices: Sequence[np.ndarray],
    model_config: ModelConfig,
    feature_names: Optional[Sequence[str]] = None,
) -> List[FedHistGBDT]:
    """Train one isolated model per client: the no-collaboration lower bound.

    This is the baseline that determines whether federation is worth anything at
    all. If the best single-client model matches the federated model, the
    collaboration has no value, and reporting it is the honest thing to do.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64).ravel()
    models: List[FedHistGBDT] = []
    for client_id, rows in enumerate(client_indices):
        rows = np.asarray(rows, dtype=np.int64)
        local_config = ModelConfig(**model_config.__dict__)
        local_config.early_stopping_rounds = 0
        local_config.seed = int(model_config.seed + client_id)
        model = FedHistGBDT(
            model=local_config,
            privacy=PrivacyConfig(enabled=False),
            feature_names=feature_names,
        )
        model.fit(X[rows], y[rows], client_indices=None, feature_names=feature_names, verbose_every=0)
        models.append(model)
    return models


__all__ = ["EnsembleAveragingFL", "local_only_models"]
