"""Gradient/Hessian histogram construction, compression and accounting.

Computes local gradient/hessian (G, H) histograms per client using fast vectorized NumPy bincount.
Applies int16 quantization and sibling subtraction to cut communication bandwidth, while CommunicationLedger meters every byte.


This is the communication substrate of FedHistGBDT. Three standard-but-essential
optimisations are implemented and each is independently ablatable, because the
communication/accuracy trade-off they induce is one of the paper's results:

1. **Per-tree feature subsampling.** Only ``m`` of ``F`` features are considered
   per tree, so only ``m`` histogram rows are ever transmitted.
2. **Integer quantisation.** Histograms are scaled to a signed integer grid
   before transmission. At 16 bits the reconstruction error is far below the
   gradient noise floor; at 8 bits it starts to bite, which the ablation shows.
3. **Sibling subtraction.** A node's two children partition its rows, so
   ``H_right = H_parent - H_left``. Building only the histogram of the smaller
   child halves the dominant cost, exactly as in centralized histogram boosting.

Every transmitted byte is counted by :class:`CommunicationLedger`, so the paper
reports measured traffic rather than an estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def build_histograms(
    codes: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    rows: np.ndarray,
    features: np.ndarray,
    max_bins: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Accumulate ``(G, H)`` histograms for a node.

    Parameters
    ----------
    codes:
        ``(n_rows, n_features)`` ``uint8`` bin codes.
    gradients, hessians:
        Per-row first and second order gradients, length ``n_rows``.
    rows:
        Row indices belonging to the node being split.
    features:
        Feature indices sampled for the current tree.
    max_bins:
        Bins per feature, including the reserved missing bin.

    Returns
    -------
    Two ``(len(features), max_bins)`` float64 arrays.

    Notes
    -----
    The whole accumulation is two ``bincount`` calls on a flattened
    ``feature-major`` index. That keeps the inner loop in compiled NumPy rather
    than Python, which is what makes a pure-NumPy federated booster fast enough
    to run the full experiment grid.
    """
    n_features = int(features.size)
    if rows.size == 0:
        zeros = np.zeros((n_features, max_bins), dtype=np.float64)
        return zeros, zeros.copy()

    block = codes[np.ix_(rows, features)].astype(np.int32, copy=False)
    offsets = (np.arange(n_features, dtype=np.int32) * max_bins)[None, :]
    flat = (block + offsets).ravel()

    length = n_features * max_bins
    grad_weights = np.repeat(gradients[rows].astype(np.float64), n_features)
    hess_weights = np.repeat(hessians[rows].astype(np.float64), n_features)

    grad_hist = np.bincount(flat, weights=grad_weights, minlength=length)
    hess_hist = np.bincount(flat, weights=hess_weights, minlength=length)
    return (
        grad_hist.reshape(n_features, max_bins),
        hess_hist.reshape(n_features, max_bins),
    )


def quantize(histogram: np.ndarray, bits: int) -> Tuple[np.ndarray, float, int]:
    """Quantise a histogram to a signed integer grid.

    Returns the dequantised array, the scale used, and the number of bytes the
    quantised payload would occupy on the wire.

    ``bits <= 0`` disables quantisation and reports float64 traffic.
    """
    n_elements = int(histogram.size)
    if bits <= 0:
        return histogram, 1.0, n_elements * 8
    if bits not in (8, 16, 32):
        raise ValueError("quantize_bits must be 0, 8, 16 or 32")

    limit = float(2 ** (bits - 1) - 1)
    magnitude = float(np.max(np.abs(histogram))) if n_elements else 0.0
    if magnitude == 0.0 or not np.isfinite(magnitude):
        return np.zeros_like(histogram), 1.0, n_elements * (bits // 8) + 8

    scale = limit / magnitude
    quantised = np.rint(histogram * scale)
    np.clip(quantised, -limit, limit, out=quantised)
    dequantised = quantised / scale
    # Payload plus one float64 scale factor per release.
    return dequantised, scale, n_elements * (bits // 8) + 8


@dataclass
class CommunicationLedger:
    """Measured, itemised communication accounting.

    Separating uplink from downlink matters: histogram traffic scales with the
    number of clients while the broadcast split decision does not, which is
    precisely the asymmetry that makes this protocol cheap.
    """

    uplink_bytes: int = 0
    downlink_bytes: int = 0
    n_histogram_releases: int = 0
    n_broadcasts: int = 0
    setup_bytes: int = 0
    items: Dict[str, int] = field(default_factory=dict)

    def record_uplink(self, nbytes: int, label: str = "histogram") -> None:
        self.uplink_bytes += int(nbytes)
        self.items[label] = self.items.get(label, 0) + int(nbytes)

    def record_downlink(self, nbytes: int, label: str = "split") -> None:
        self.downlink_bytes += int(nbytes)
        self.items[label] = self.items.get(label, 0) + int(nbytes)

    def record_setup(self, nbytes: int, label: str = "bin_sketch") -> None:
        self.setup_bytes += int(nbytes)
        self.items[label] = self.items.get(label, 0) + int(nbytes)

    @property
    def total_bytes(self) -> int:
        return int(self.uplink_bytes + self.downlink_bytes + self.setup_bytes)

    def report(self) -> Dict[str, object]:
        return {
            "uplink_bytes": int(self.uplink_bytes),
            "downlink_bytes": int(self.downlink_bytes),
            "setup_bytes": int(self.setup_bytes),
            "total_bytes": self.total_bytes,
            "total_mb": round(self.total_bytes / (1024.0 * 1024.0), 4),
            "n_histogram_releases": int(self.n_histogram_releases),
            "n_broadcasts": int(self.n_broadcasts),
            "itemised_bytes": dict(sorted(self.items.items())),
        }


# Bytes for one broadcast split decision: feature id (int32), threshold bin
# (uint8), missing direction (uint8), two leaf values (float64), node id (int32).
BROADCAST_BYTES = 4 + 1 + 1 + 8 + 8 + 4


def theoretical_histogram_bytes(
    n_features: int,
    max_bins: int,
    bits: int,
    n_clients: int,
    n_nodes: int,
) -> int:
    """Closed-form uplink cost, used to cross-check the measured ledger.

    Two histograms (G and H) of ``n_features x max_bins`` entries are sent per
    node per client.
    """
    width = 8 if bits <= 0 else bits // 8
    per_release = 2 * (n_features * max_bins * width + 8)
    return int(per_release * n_clients * n_nodes)


def subtract_histograms(
    parent: Tuple[np.ndarray, np.ndarray],
    child: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Derive a sibling histogram by subtraction, clamping negative hessians.

    Under differential privacy the subtraction can produce small negative
    hessian mass; clamping is post-processing and costs no privacy budget.
    """
    grad = parent[0] - child[0]
    hess = np.maximum(parent[1] - child[1], 0.0)
    return grad, hess


__all__ = [
    "BROADCAST_BYTES",
    "CommunicationLedger",
    "build_histograms",
    "quantize",
    "subtract_histograms",
    "theoretical_histogram_bytes",
]
