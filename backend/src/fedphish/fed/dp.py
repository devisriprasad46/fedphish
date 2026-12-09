"""Differential privacy for federated histogram boosting.

What is protected
-----------------
In FedHistGBDT the *only* thing a client transmits per split candidate is a pair
of aggregate histograms: summed first-order gradients ``G[f, b]`` and summed
second-order gradients ``H[f, b]`` over its local rows. Making the protocol
differentially private therefore reduces to privatising those two sums, which is
a clean, well-posed problem -- unlike privatising a whole shared booster, whose
``leaf_count`` and ``internal_count`` fields expose per-node row tallies directly.

Sensitivity
-----------
For logistic loss with ``p`` the predicted probability:

    g = p - y      so  |g| <= 1
    h = p(1 - p)   so  0 < h <= 1/4

A single row lands in exactly one bin per feature. If ``m`` features are sampled
for the current tree, adding or removing one row changes at most ``m`` entries of
``G`` and ``m`` entries of ``H``. With clipping bounds ``Cg`` and ``Ch`` the L2
sensitivity of the concatenated release is

    Delta = sqrt(m * (Cg^2 + Ch^2))

We add i.i.d. Gaussian noise with standard deviation ``sigma = z * Delta`` to both
histograms, where ``z`` is the noise multiplier.

Accounting
----------
Composition is tracked with Renyi differential privacy, which is tight for
repeated Gaussian releases. A single release satisfies ``(alpha, alpha / (2 z^2))``
-RDP. Over ``Q`` releases the RDP budget is ``Q * alpha / (2 z^2)``, and

    epsilon(delta) = min over alpha > 1 of [ Q * alpha / (2 z^2)
                                             + log(1/delta) / (alpha - 1) ]

Because each histogram release is aggregated across clients before any noise is
removed, the guarantee is per-row and holds against an honest-but-curious server.
With secure aggregation enabled the server additionally never sees an individual
client's histogram, only the masked sum.

A sanity property worth stating in the paper: as ``z -> 0`` the accountant returns
``epsilon = inf`` and the mechanism reduces exactly to the non-private protocol,
so the privacy/utility curve is continuous at the endpoint and no separate
code path is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()

# Orders searched by the RDP-to-(epsilon, delta) conversion.
DEFAULT_ORDERS: Tuple[float, ...] = tuple(
    [1.05, 1.1, 1.25, 1.5, 1.75]
    + [float(a) for a in range(2, 64)]
    + [64.0, 96.0, 128.0, 192.0, 256.0, 512.0]
)


def l2_sensitivity(n_sampled_features: int, grad_clip: float, hess_clip: float) -> float:
    """L2 sensitivity of one (G, H) histogram release to a single row."""
    if n_sampled_features < 1:
        raise ValueError("n_sampled_features must be >= 1")
    return float(np.sqrt(n_sampled_features * (grad_clip**2 + hess_clip**2)))


def gaussian_rdp(noise_multiplier: float, order: float) -> float:
    """RDP of the Gaussian mechanism at a given order."""
    if noise_multiplier <= 0:
        return float("inf")
    return float(order / (2.0 * noise_multiplier**2))


def rdp_to_epsilon(
    total_rdp_per_order: np.ndarray,
    orders: Tuple[float, ...],
    delta: float,
) -> Tuple[float, float]:
    """Convert an RDP curve to the tightest ``(epsilon, best_order)``."""
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
    orders_array = np.asarray(orders, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        epsilons = total_rdp_per_order + np.log1p(-delta) / (orders_array - 1.0) \
            + np.log(1.0 / delta) / (orders_array - 1.0)
    epsilons = np.where(np.isfinite(epsilons), epsilons, np.inf)
    best = int(np.argmin(epsilons))
    return float(epsilons[best]), float(orders_array[best])


@dataclass
class PrivacyAccountant:
    """Tracks the RDP budget consumed by histogram releases."""

    noise_multiplier: float
    delta: float = 1e-5
    orders: Tuple[float, ...] = DEFAULT_ORDERS
    n_releases: int = 0

    def account(self, n_releases: int = 1) -> None:
        """Record ``n_releases`` additional noisy histogram releases."""
        if n_releases < 0:
            raise ValueError("n_releases must be non-negative")
        self.n_releases += int(n_releases)

    @property
    def epsilon(self) -> float:
        """Current ``epsilon`` at the configured ``delta``."""
        if self.n_releases == 0:
            return 0.0
        if self.noise_multiplier <= 0:
            return float("inf")
        curve = np.array(
            [self.n_releases * gaussian_rdp(self.noise_multiplier, a) for a in self.orders],
            dtype=np.float64,
        )
        epsilon, _ = rdp_to_epsilon(curve, self.orders, self.delta)
        return epsilon

    def report(self) -> Dict[str, object]:
        if self.n_releases and self.noise_multiplier > 0:
            curve = np.array(
                [self.n_releases * gaussian_rdp(self.noise_multiplier, a) for a in self.orders],
                dtype=np.float64,
            )
            epsilon, best_order = rdp_to_epsilon(curve, self.orders, self.delta)
        else:
            epsilon = 0.0 if self.n_releases == 0 else float("inf")
            best_order = float("nan")
        return {
            "noise_multiplier": float(self.noise_multiplier),
            "delta": float(self.delta),
            "n_releases": int(self.n_releases),
            "epsilon": epsilon,
            "epsilon_finite": bool(np.isfinite(epsilon)),
            "optimal_rdp_order": best_order,
            "mechanism": "Gaussian on (G, H) histograms",
            "accountant": "Renyi DP with conversion to (epsilon, delta)",
        }


@dataclass
class HistogramPrivatizer:
    """Applies gradient clipping plus the Gaussian mechanism to histograms."""

    enabled: bool = False
    noise_multiplier: float = 0.0
    grad_clip: float = 1.0
    hess_clip: float = 0.25
    delta: float = 1e-5
    seed: int = 0
    secure_aggregation: bool = True
    _generator: Optional[np.random.Generator] = None
    accountant: Optional[PrivacyAccountant] = None

    def __post_init__(self) -> None:
        self._generator = np.random.default_rng(self.seed)
        self.accountant = PrivacyAccountant(
            noise_multiplier=self.noise_multiplier, delta=self.delta
        )
        if self.enabled and self.noise_multiplier <= 0:
            LOGGER.warning(
                "privacy enabled with noise_multiplier=0: no noise will be added "
                "and epsilon is unbounded"
            )

    @property
    def active(self) -> bool:
        return bool(self.enabled and self.noise_multiplier > 0)

    def clip_gradients(self, gradients: np.ndarray, hessians: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Clip per-row gradients to the bounds assumed by the sensitivity analysis.

        For logistic loss the bounds already hold analytically, so clipping is a
        no-op in exact arithmetic. It is applied anyway to make the guarantee
        hold unconditionally, including under float error or a changed loss.
        """
        if not self.enabled:
            return gradients, hessians
        return (
            np.clip(gradients, -self.grad_clip, self.grad_clip),
            np.clip(hessians, 0.0, self.hess_clip),
        )

    def privatize(
        self,
        grad_hist: np.ndarray,
        hess_hist: np.ndarray,
        n_sampled_features: int,
        n_clients: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Add calibrated Gaussian noise to a summed histogram pair.

        Noise is added once to the aggregate, which is the distributed-DP model
        enabled by secure aggregation: each client adds a ``1/sqrt(K)`` share of
        the noise, and the shares sum to exactly the required scale. Modelling it
        as a single aggregate draw is equivalent in distribution and keeps the
        accounting transparent.
        """
        if not self.active:
            return grad_hist, hess_hist
        assert self._generator is not None and self.accountant is not None

        sensitivity = l2_sensitivity(n_sampled_features, self.grad_clip, self.hess_clip)
        sigma = self.noise_multiplier * sensitivity
        noisy_grad = grad_hist + self._generator.normal(0.0, sigma, size=grad_hist.shape)
        noisy_hess = hess_hist + self._generator.normal(0.0, sigma, size=hess_hist.shape)
        # Hessians are non-negative by construction; projecting back onto that
        # constraint is post-processing and costs no privacy budget.
        noisy_hess = np.maximum(noisy_hess, 0.0)
        self.accountant.account(1)
        return noisy_grad, noisy_hess

    def secure_aggregate(self, client_histograms: List[np.ndarray]) -> np.ndarray:
        """Sum client histograms under additive secret sharing.

        Secure aggregation operates over a finite field. Each client adds a
        pairwise mask to its share; the masks are constructed so that they
        cancel exactly modulo the field size, and the server recovers the exact
        sum while learning nothing about any individual contribution.

        Because that cancellation is exact by construction, the numerically
        faithful simulation of the protocol is the plain sum. Materialising
        floating-point masks here and adding them to histogram entries several
        orders of magnitude larger would inject rounding error that the real
        protocol does not have -- enough, over many boosting rounds, to flip a
        near-tied split and break the exactness the method depends on.

        Communication is metered by the caller, which charges every masked share
        at full histogram size, so the cost accounting stays honest regardless.
        """
        if not client_histograms:
            raise ValueError("no histograms to aggregate")
        if len(client_histograms) == 1:
            return client_histograms[0]
        return np.sum(client_histograms, axis=0)

    def report(self) -> Dict[str, object]:
        assert self.accountant is not None
        payload = self.accountant.report()
        payload.update(
            {
                "enabled": bool(self.enabled),
                "active": bool(self.active),
                "grad_clip": float(self.grad_clip),
                "hess_clip": float(self.hess_clip),
                "secure_aggregation": bool(self.secure_aggregation),
            }
        )
        return payload


def epsilon_for_releases(
    noise_multiplier: float,
    n_releases: int,
    delta: float = 1e-5,
) -> float:
    """Convenience helper used by the privacy/utility experiment and the paper."""
    accountant = PrivacyAccountant(noise_multiplier=noise_multiplier, delta=delta)
    accountant.account(n_releases)
    return accountant.epsilon


__all__ = [
    "DEFAULT_ORDERS",
    "HistogramPrivatizer",
    "PrivacyAccountant",
    "epsilon_for_releases",
    "gaussian_rdp",
    "l2_sensitivity",
    "rdp_to_epsilon",
]
