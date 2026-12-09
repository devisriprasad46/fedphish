"""Federated client partitioning, including controlled non-IID regimes.


Splits the training indices across simulated federated clients (e.g., banks or ISPs).
Supports both IID and Dirichlet non-IID distributions to test how the model handles unbalanced client data.


The project this replaces split its data into four *IID* shards whose phishing
rates agreed to within 0.54 percentage points. That is the easiest possible
federated setting, so the reported federated result carried no information about
federated learning: a single client alone scored within 0.04 points of the
federation.

This module supplies the standard benchmark partitioners used in the federated
learning literature so that robustness to heterogeneity can actually be
measured:

* ``iid``            -- uniform random shards (the easy control condition).
* ``dirichlet``      -- label skew via Dir(alpha) per class; alpha -> 0 is extreme
                        skew, alpha -> infinity approaches IID. This is the
                        NIID-Bench protocol.
* ``quantity``       -- Dirichlet-skewed *shard sizes* with IID labels, so volume
                        imbalance can be separated from label imbalance.
* ``feature``        -- feature-space skew: clients are formed by partitioning a
                        chosen column's value range, emulating organisations that
                        observe structurally different traffic (for example
                        different ASN blocks).
* ``pathological``   -- each client sees a small fixed number of label shards, the
                        classic worst case from the original FedAvg paper.

Every partitioner returns disjoint index arrays covering the input exactly, and
guarantees each client keeps at least ``min_client_samples`` rows and both
classes where feasible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from fedphish.config import PartitionConfig
from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()

SCHEMES = ("iid", "dirichlet", "quantity", "feature", "pathological")


@dataclass
class Partition:
    """A federated partition of one training split."""

    scheme: str
    client_indices: List[np.ndarray]
    parameters: Dict[str, object]

    @property
    def n_clients(self) -> int:
        return len(self.client_indices)

    @property
    def sizes(self) -> List[int]:
        return [int(idx.size) for idx in self.client_indices]

    def positive_rates(self, y: np.ndarray) -> List[float]:
        return [float((y[idx] == 1).mean()) if idx.size else 0.0 for idx in self.client_indices]

    def heterogeneity(self, y: np.ndarray) -> Dict[str, float]:
        """Quantify how non-IID this partition actually is.

        Reporting the realised skew rather than only the requested alpha is what
        lets a reader verify that the heterogeneity sweep did what it claims.
        """
        rates = np.asarray(self.positive_rates(y), dtype="float64")
        sizes = np.asarray(self.sizes, dtype="float64")
        weights = sizes / max(sizes.sum(), 1.0)
        global_rate = float((y == 1).mean())

        # Mean total-variation distance between each client's label distribution
        # and the global one.
        tv = float(np.sum(weights * np.abs(rates - global_rate)))

        # Weighted Jensen-Shannon divergence, a bounded symmetric alternative.
        def entropy(p: np.ndarray) -> np.ndarray:
            q = np.clip(p, 1e-12, 1 - 1e-12)
            return -(q * np.log(q) + (1 - q) * np.log(1 - q))

        mixture = float(np.sum(weights * rates))
        js = float(entropy(np.array([mixture]))[0] - np.sum(weights * entropy(rates)))

        return {
            "label_tv_distance": tv,
            "label_js_divergence": max(js, 0.0),
            "positive_rate_min": float(rates.min()),
            "positive_rate_max": float(rates.max()),
            "positive_rate_spread": float(rates.max() - rates.min()),
            "size_min": int(sizes.min()),
            "size_max": int(sizes.max()),
            "size_imbalance_ratio": float(sizes.max() / max(sizes.min(), 1.0)),
        }

    def summary(self, y: np.ndarray) -> Dict[str, object]:
        return {
            "scheme": self.scheme,
            "n_clients": self.n_clients,
            "parameters": dict(self.parameters),
            "sizes": self.sizes,
            "positive_rates": [round(r, 6) for r in self.positive_rates(y)],
            **self.heterogeneity(y),
        }


def _repair(
    assignments: List[List[int]],
    y: np.ndarray,
    n_clients: int,
    min_samples: int,
    generator: np.random.Generator,
) -> List[np.ndarray]:
    """Move rows from the largest clients until every client is viable.

    A client with zero positives or a handful of rows cannot compute a usable
    gradient histogram, so degenerate draws are repaired rather than silently
    accepted. The repair is logged so the paper can state it explicitly.
    """
    lists = [list(a) for a in assignments]
    moved = 0

    def donor() -> int:
        return int(np.argmax([len(a) for a in lists]))

    # Guarantee a minimum row count.
    for client in range(n_clients):
        while len(lists[client]) < min_samples:
            source = donor()
            if source == client or len(lists[source]) <= min_samples:
                break
            lists[client].append(lists[source].pop())
            moved += 1

    # Guarantee both classes are present where the population allows it.
    classes = np.unique(y)
    if classes.size > 1:
        for client in range(n_clients):
            present = set(np.unique(y[np.asarray(lists[client], dtype=int)]).tolist())
            for label in classes:
                if label in present:
                    continue
                for source in np.argsort([-len(a) for a in lists]):
                    source = int(source)
                    if source == client:
                        continue
                    candidates = [i for i in lists[source] if y[i] == label]
                    if len(candidates) > 2:
                        chosen = candidates[0]
                        lists[source].remove(chosen)
                        lists[client].append(chosen)
                        moved += 1
                        break

    if moved:
        LOGGER.info("partition repair moved %d rows to keep every client viable", moved)
    return [np.sort(np.asarray(a, dtype=np.int64)) for a in lists]


def partition_indices(
    y: np.ndarray,
    X: Optional[np.ndarray] = None,
    features: Optional[Sequence[str]] = None,
    config: Optional[PartitionConfig] = None,
    scheme: Optional[str] = None,
    n_clients: Optional[int] = None,
    alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> Partition:
    """Partition row indices ``0..len(y)-1`` across federated clients."""
    config = config or PartitionConfig()
    scheme = (scheme or config.scheme).lower()
    n_clients = int(n_clients or config.n_clients)
    alpha = float(config.alpha if alpha is None else alpha)
    seed = int(config.seed if seed is None else seed)

    if scheme not in SCHEMES:
        raise ValueError("unknown scheme %r; expected one of %s" % (scheme, list(SCHEMES)))
    if n_clients < 1:
        raise ValueError("n_clients must be >= 1")

    n = int(y.shape[0])
    generator = np.random.default_rng(seed)
    parameters: Dict[str, object] = {"seed": seed, "n_clients": n_clients}

    if n_clients == 1:
        return Partition(scheme, [np.arange(n, dtype=np.int64)], parameters)

    assignments: List[List[int]] = [[] for _ in range(n_clients)]

    if scheme == "iid":
        order = generator.permutation(n)
        for client, chunk in enumerate(np.array_split(order, n_clients)):
            assignments[client] = chunk.tolist()

    elif scheme == "dirichlet":
        parameters["alpha"] = alpha
        for label in np.unique(y):
            members = np.flatnonzero(y == label)
            generator.shuffle(members)
            proportions = generator.dirichlet(np.repeat(alpha, n_clients))
            cuts = (np.cumsum(proportions) * members.size).astype(int)[:-1]
            for client, chunk in enumerate(np.split(members, cuts)):
                assignments[client].extend(chunk.tolist())

    elif scheme == "quantity":
        parameters["alpha"] = alpha
        order = generator.permutation(n)
        proportions = generator.dirichlet(np.repeat(alpha, n_clients))
        cuts = (np.cumsum(proportions) * n).astype(int)[:-1]
        for client, chunk in enumerate(np.split(order, cuts)):
            assignments[client] = chunk.tolist()

    elif scheme == "feature":
        if X is None or features is None:
            raise ValueError("feature-skew partitioning requires X and features")
        column = config.natural_feature
        if column not in features:
            LOGGER.warning(
                "natural_feature %r absent; falling back to the widest-range column", column
            )
            spread = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
            column_index = int(np.nanargmax(np.where(np.isfinite(spread), spread, -np.inf)))
            column = str(features[column_index])
        else:
            column_index = list(features).index(column)
        parameters["feature"] = column

        values = X[:, column_index].astype("float64")
        # Missing values form their own group, then quantile-cut the observed part.
        observed = np.flatnonzero(np.isfinite(values))
        absent = np.flatnonzero(~np.isfinite(values))
        if observed.size:
            quantiles = np.quantile(values[observed], np.linspace(0, 1, n_clients + 1)[1:-1])
            buckets = np.searchsorted(quantiles, values[observed], side="right")
            for client in range(n_clients):
                assignments[client].extend(observed[buckets == client].tolist())
        for position, row in enumerate(absent):
            assignments[position % n_clients].append(int(row))

    else:  # pathological
        shards_per_client = max(2, int(parameters.setdefault("shards_per_client", 2)))
        order = np.argsort(y, kind="stable")
        shards = np.array_split(order, n_clients * shards_per_client)
        shard_order = generator.permutation(len(shards))
        for position, shard_id in enumerate(shard_order):
            assignments[position % n_clients].extend(shards[shard_id].tolist())

    client_indices = _repair(assignments, y, n_clients, config.min_client_samples, generator)

    covered = np.concatenate(client_indices)
    if covered.size != n or np.unique(covered).size != n:
        raise RuntimeError("partition is not an exact cover; this is a bug")

    partition = Partition(scheme, client_indices, parameters)
    LOGGER.info(
        "%s partition: K=%d sizes=%s positive rates=%s",
        scheme,
        n_clients,
        partition.sizes,
        [round(r, 4) for r in partition.positive_rates(y)],
    )
    return partition


__all__ = ["Partition", "partition_indices", "SCHEMES"]
