"""Experiment suite.

Each module exposes ``NAME`` and ``run(config) -> dict``. The runner discovers
them through ``REGISTRY`` so adding an experiment requires no change to the
runner itself.
"""

from typing import Callable, Dict, List, Tuple

from fedphish.experiments import (
    exp01_main,
    exp02_noniid,
    exp03_cost_tiers,
    exp04_privacy,
    exp05_ablation,
    exp06_convergence,
    exp07_efficiency,
)
from fedphish.experiments.common import (
    PreparedData,
    clear_cache,
    federated_centralized_parity,
    leave_one_client_out,
    metrics_row,
    prepare,
    train_federated,
)

# Ordered so that experiment 3 runs before the dashboard bundle is needed and
# cheaper experiments surface failures early.
REGISTRY: List[Tuple[str, str, Callable]] = [
    (exp01_main.NAME, "Main comparison and significance testing", exp01_main.run),
    (exp02_noniid.NAME, "Non-IID robustness and client scaling", exp02_noniid.run),
    (exp03_cost_tiers.NAME, "Feature cost tiers and deployment frontier", exp03_cost_tiers.run),
    (exp04_privacy.NAME, "Privacy/utility and membership inference", exp04_privacy.run),
    (exp05_ablation.NAME, "Component ablation study", exp05_ablation.run),
    (exp06_convergence.NAME, "Convergence and communication efficiency", exp06_convergence.run),
    (exp07_efficiency.NAME, "Computational efficiency and scalability", exp07_efficiency.run),
]

EXPERIMENT_NAMES: List[str] = [name for name, _, _ in REGISTRY]


def get(name: str) -> Callable:
    """Look up an experiment's run function by name."""
    for registered, _, function in REGISTRY:
        if registered == name:
            return function
    raise KeyError(f"unknown experiment '{name}'; available: {', '.join(EXPERIMENT_NAMES)}")


__all__ = [
    "EXPERIMENT_NAMES",
    "PreparedData",
    "REGISTRY",
    "clear_cache",
    "federated_centralized_parity",
    "get",
    "leave_one_client_out",
    "metrics_row",
    "prepare",
    "train_federated",
]
