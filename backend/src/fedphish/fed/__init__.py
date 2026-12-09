"""The federated substrate.

This package holds the actual contribution. The protocol is:

1. Clients agree on bin edges via quantile sketches (``binning``), so every
   client discretises features identically without sharing values.
2. Each round, a client computes gradients and hessians for its own rows and
   accumulates them into per-feature, per-bin sums (``histogram``).
3. Optional Gaussian noise is added to those sums and charged to a formal
   privacy budget (``dp``).
4. The server adds the client histograms together and selects the best split
   from the totals (``tree``).
5. The split is broadcast; clients partition their own rows locally. Raw data
   never moves.

Because step 4 only ever adds numbers, the result does not depend on how rows
were distributed across clients. With noise disabled, the resulting ensemble is
identical to one trained on the pooled data -- verified in the test suite.
"""

from fedphish.fed.binning import MAX_SUPPORTED_BINS, BinMapper, sketch_bytes
from fedphish.fed.dp import (
    DEFAULT_ORDERS,
    HistogramPrivatizer,
    PrivacyAccountant,
    epsilon_for_releases,
    gaussian_rdp,
    l2_sensitivity,
    rdp_to_epsilon,
)
from fedphish.fed.ensemble_baseline import EnsembleAveragingFL, local_only_models
from fedphish.fed.fedhistgbdt import FedHistGBDT, logloss, sigmoid
from fedphish.fed.histogram import (
    BROADCAST_BYTES,
    CommunicationLedger,
    build_histograms,
    quantize,
    subtract_histograms,
    theoretical_histogram_bytes,
)
from fedphish.fed.tree import (
    HistTree,
    SplitCandidate,
    best_split,
    leaf_value,
    structure_score,
)

__all__ = [
    "BROADCAST_BYTES",
    "DEFAULT_ORDERS",
    "MAX_SUPPORTED_BINS",
    "BinMapper",
    "CommunicationLedger",
    "EnsembleAveragingFL",
    "FedHistGBDT",
    "HistTree",
    "HistogramPrivatizer",
    "PrivacyAccountant",
    "SplitCandidate",
    "best_split",
    "build_histograms",
    "epsilon_for_releases",
    "gaussian_rdp",
    "l2_sensitivity",
    "leaf_value",
    "local_only_models",
    "logloss",
    "quantize",
    "rdp_to_epsilon",
    "sigmoid",
    "sketch_bytes",
    "structure_score",
    "subtract_histograms",
    "theoretical_histogram_bytes",
]
