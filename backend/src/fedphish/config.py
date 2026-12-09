"""Typed, serialisable configuration for the whole FedPhish pipeline.

All experiment knobs live here.  A run is fully described by a single
:class:`RunConfig`, which is dumped verbatim into every result file so that any
number in the paper can be traced back to the exact configuration that produced
it.

Three profiles are provided:

``fast``      ~5-10 min   smoke / debugging / CI
``standard``  ~35-60 min  the numbers reported in the paper (default)
``full``      ~2-4 h      extended seeds and sweeps for the camera-ready
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    """Dataset loading, cleaning and splitting."""

    csv_name: str = "dataset_small.csv"
    target_column: str = "phishing"
    #: In the Mendeley schema ``-1`` is a *sentinel* meaning "could not be
    #: measured", not a real value.  We convert it to NaN and let the tree
    #: learner route missing values explicitly.
    sentinel_to_nan: bool = True
    #: Remove exact duplicate feature rows *before* splitting.  Skipping this
    #: step leaks identical rows across train/test.
    drop_duplicates: bool = True
    #: Add binary "was missing" indicator columns for features whose missing
    #: rate exceeds this threshold.
    missing_indicator_threshold: float = 0.20
    add_engineered_features: bool = True
    #: Split fractions (train / calibration / test).  The calibration split is
    #: used *only* for conformal thresholding and never for fitting.
    train_frac: float = 0.70
    calib_frac: float = 0.10
    test_frac: float = 0.20
    split_seed: int = 20260805


@dataclass
class PartitionConfig:
    """How the training split is divided across federated clients."""

    #: ``iid`` | ``dirichlet`` | ``quantity`` | ``feature`` | ``pathological``
    scheme: str = "dirichlet"
    n_clients: int = 4
    #: Dirichlet concentration.  Small -> severe label skew.
    alpha: float = 0.5
    #: Feature used to build "natural" organisational silos (hosting-provider
    #: style partitioning).  Only used when ``scheme == "feature"``.
    natural_feature: str = "asn_ip"
    min_client_samples: int = 200
    seed: int = 7


@dataclass
class ModelConfig:
    """Hyper-parameters of the (federated) histogram GBDT."""

    n_rounds: int = 200          # boosting rounds == number of global trees
    learning_rate: float = 0.10
    max_leaves: int = 31
    max_depth: int = 8
    min_child_weight: float = 1e-3   # minimum summed hessian in a leaf
    min_samples_leaf: int = 20
    lambda_l2: float = 1.0
    gamma: float = 0.0               # minimum gain to split
    max_bins: int = 64               # histogram resolution (+1 missing bin)
    #: Fraction of features whose histograms are communicated per tree.
    #: This is the primary communication-efficiency lever.
    feature_fraction: float = 0.50
    #: Bit-width used to quantise transmitted histograms (0 = float32, no
    #: quantisation).  8 or 16 give large communication savings.
    quantize_bits: int = 16
    #: Reuse the parent histogram minus the sibling instead of recomputing.
    sibling_subtraction: bool = True
    early_stopping_rounds: int = 30
    seed: int = 0


@dataclass
class PrivacyConfig:
    """Differentially private histogram aggregation."""

    enabled: bool = False
    #: Gaussian noise multiplier applied to each transmitted histogram.
    noise_multiplier: float = 0.0
    grad_clip: float = 1.0    # |g| <= 1 holds analytically for logloss
    hess_clip: float = 0.25   # h  <= 1/4 holds analytically for logloss
    delta: float = 1e-5
    #: Simulated additive secret-sharing masks (secure aggregation).  Purely
    #: an accounting/communication effect; results are numerically identical.
    secure_aggregation: bool = True


@dataclass
class ConformalConfig:
    """Distribution-free false-positive control."""

    #: Target false-positive rate for the BLOCK action.
    target_fpr: float = 0.01
    #: Target false-negative rate for the ALLOW action (drives the WARN band).
    target_fnr: float = 0.01
    sweep: List[float] = field(default_factory=lambda: [0.001, 0.005, 0.01, 0.02, 0.05, 0.10])


@dataclass
class ExperimentConfig:
    """Which experiments run, and their sweep grids."""

    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    dirichlet_alphas: List[float] = field(default_factory=lambda: [0.05, 0.1, 0.5, 1.0, 100.0])
    client_counts: List[int] = field(default_factory=lambda: [2, 4, 8, 16])
    # The sweep has to reach an epsilon a reviewer will accept. Measured on
    # this workload the accountant gives eps 13250 / 3485 / 968 / 288 / 78 at
    # z = 0.5 / 1 / 2 / 4 / 8, i.e. roughly eps ~ 1/z^2 in this regime. Stopping
    # at z = 8 would leave every point above eps = 77, so the frontier would
    # never enter the conventionally meaningful eps <= 10 region and the whole
    # privacy claim would be indefensible. Extending to z = 32 and z = 64
    # brings the tail down to roughly eps 7 and eps 2.
    dp_noise_multipliers: List[float] = field(
        default_factory=lambda: [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    )
    feature_fractions: List[float] = field(default_factory=lambda: [0.15, 0.25, 0.50, 1.0])
    quantize_bit_grid: List[int] = field(default_factory=lambda: [0, 16, 8])
    bootstrap_iters: int = 2000


@dataclass
class RuntimeConfig:
    """Bookkeeping / execution behaviour."""

    profile: str = "standard"
    #: Skip an experiment when its result JSON already exists.
    resume: bool = True
    save_figures_pdf: bool = True
    figure_dpi: int = 320
    verbose: bool = True
    #: Skip baselines that need optional third-party libraries (scikit-learn,
    #: LightGBM, XGBoost).  The pure-NumPy baselines always run, so the main
    #: comparison table is complete even on a bare Python install.
    skip_optional_baselines: bool = False


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    """Complete description of one end-to-end run."""

    data: DataConfig = field(default_factory=DataConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    conformal: ConformalConfig = field(default_factory=ConformalConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    # -- (de)serialisation ---------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RunConfig":
        return _build(cls, payload)

    @classmethod
    def load(cls, path: Path) -> "RunConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def copy_with(self, **overrides: Any) -> "RunConfig":
        """Return a deep copy with dotted overrides applied.

        >>> cfg.copy_with(**{"model.n_rounds": 50, "partition.alpha": 0.1})
        """
        payload = self.to_dict()
        for dotted, value in overrides.items():
            node = payload
            parts = dotted.split(".")
            for part in parts[:-1]:
                node = node[part]
            if parts[-1] not in node:
                raise KeyError(f"unknown config key: {dotted}")
            node[parts[-1]] = value
        return RunConfig.from_dict(payload)


def _build(target: type, payload: Any) -> Any:
    """Recursively rebuild nested dataclasses from plain dicts."""
    if not is_dataclass(target):
        return payload
    kwargs: Dict[str, Any] = {}
    known = {f.name: f for f in fields(target)}
    # ``from __future__ import annotations`` stores field types as strings, so
    # resolve them back to real classes before testing whether to recurse.
    # Without this, nested sections silently stay plain dicts and every
    # ``config.runtime.verbose`` style access raises AttributeError.
    module_globals = vars(sys.modules[target.__module__])
    for key, value in (payload or {}).items():
        if key not in known:
            raise KeyError(f"unknown config key '{key}' for {target.__name__}")
        ftype = known[key].type
        if isinstance(ftype, str):
            ftype = module_globals.get(ftype, ftype)
        if is_dataclass(ftype):
            kwargs[key] = _build(ftype, value)
        else:
            kwargs[key] = value
    return target(**kwargs)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

_PROFILE_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "fast": {
        "model.n_rounds": 60,
        "model.max_bins": 32,
        "model.early_stopping_rounds": 15,
        "experiment.seeds": [0, 1],
        "experiment.dirichlet_alphas": [0.1, 0.5, 100.0],
        "experiment.client_counts": [2, 4, 8],
        "experiment.dp_noise_multipliers": [0.0, 1.0, 4.0, 32.0],
        "experiment.feature_fractions": [0.25, 0.50, 1.0],
        "experiment.bootstrap_iters": 400,
        "runtime.profile": "fast",
    },
    "standard": {
        "runtime.profile": "standard",
    },
    "full": {
        "model.n_rounds": 400,
        "model.early_stopping_rounds": 50,
        "experiment.seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "experiment.dirichlet_alphas": [0.05, 0.1, 0.25, 0.5, 1.0, 5.0, 100.0],
        "experiment.client_counts": [2, 4, 8, 16, 32],
        "experiment.dp_noise_multipliers": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
        "experiment.bootstrap_iters": 5000,
        "runtime.profile": "full",
    },
}

PROFILES = tuple(_PROFILE_OVERRIDES)


def get_config(profile: str = "standard", overrides: Dict[str, Any] | None = None) -> RunConfig:
    """Build a :class:`RunConfig` for ``profile`` with optional dotted overrides."""
    if profile not in _PROFILE_OVERRIDES:
        raise ValueError(f"unknown profile '{profile}'; choose from {PROFILES}")
    cfg = RunConfig().copy_with(**_PROFILE_OVERRIDES[profile])
    if overrides:
        cfg = cfg.copy_with(**overrides)
    return cfg


__all__ = [
    "DataConfig",
    "PartitionConfig",
    "ModelConfig",
    "PrivacyConfig",
    "ConformalConfig",
    "ExperimentConfig",
    "RuntimeConfig",
    "RunConfig",
    "get_config",
    "PROFILES",
]
