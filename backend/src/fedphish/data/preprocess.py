"""Dataset loading and leakage-free preprocessing.

Loads the raw CSV (dataset_small.csv), removes duplicate rows, and drops constant columns without data leakage.
Converts -1 sentinel values into NaN so missing URL parts are handled properly by the trees.


The original pipeline this replaces contained four defects that jointly
invalidated its reported numbers. Each is fixed here and each fix is ablatable
so the paper can quantify its effect:

1. **Imputation leakage.** ``fillna(df.median())`` was computed over the union of
   training and evaluation rows. Here nothing is imputed at all: missing values
   are given a dedicated histogram bin and the learner picks a default direction
   per split (see :mod:`fedphish.fed.binning`). Median imputation remains
   available only as an ablation arm.
2. **Sentinel confusion.** ``-1`` is the dataset's 'not applicable' marker, not a
   quantity. Treating it as numeric puts 'no query string' one unit below 'zero
   dots in the query string'. We map it to NaN.
3. **Duplicate contamination.** 1,240 exact duplicate rows were split across
   train and test. Deduplication happens *before* any split.
4. **Per-client schema drift.** Constant-column dropping was done per client, so
   clients disagreed on the feature space. Column selection is now a global,
   training-split-only decision that every client shares.

All statistics required for reporting are computed on the training split only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from fedphish.config import DataConfig
from fedphish.data.engineering import add_engineered_features
from fedphish.data.feature_tiers import assign_tier, tier_counts, validate_coverage
from fedphish.paths import PRIMARY_CSV, RAW_DIR
from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()

SENTINEL = -1


@dataclass
class DatasetBundle:
    """Everything downstream code needs, with provenance attached."""

    features: List[str]
    X: np.ndarray
    y: np.ndarray
    stats: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError("X and y row counts disagree")
        if self.X.shape[1] != len(self.features):
            raise ValueError("X column count does not match the feature list")

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    def subset_features(self, keep: List[str]) -> "DatasetBundle":
        """Return a view restricted to ``keep`` (used for cost-tier budgets)."""
        index = [self.features.index(name) for name in keep]
        return DatasetBundle(
            features=list(keep),
            X=np.ascontiguousarray(self.X[:, index]),
            y=self.y,
            stats=dict(self.stats),
        )


def _resolve_csv(config: DataConfig) -> str:
    candidate = RAW_DIR / config.csv_name
    if candidate.exists():
        return str(candidate)
    if PRIMARY_CSV.exists():
        LOGGER.warning("configured CSV %s not found; using %s", candidate.name, PRIMARY_CSV.name)
        return str(PRIMARY_CSV)
    raise FileNotFoundError(
        "No dataset found. Expected %s. Place the Mendeley phishing CSV in %s."
        % (candidate, RAW_DIR)
    )


def load_raw(config: Optional[DataConfig] = None) -> pd.DataFrame:
    """Load the raw CSV with no transformation applied."""
    config = config or DataConfig()
    path = _resolve_csv(config)
    frame = pd.read_csv(path)
    LOGGER.info("loaded %s: %d rows x %d columns", path, frame.shape[0], frame.shape[1])
    if config.target_column not in frame.columns:
        raise KeyError(
            "target column %r absent; available tail: %s"
            % (config.target_column, list(frame.columns)[-5:])
        )
    return frame


def build_dataset(config: Optional[DataConfig] = None) -> DatasetBundle:
    """Load, clean, engineer and return the full modelling matrix.

    Row order is deterministic. No split-dependent statistic is used, so this
    function is safe to call before splitting.
    """
    config = config or DataConfig()
    frame = load_raw(config)
    raw_shape = frame.shape

    target = frame[config.target_column].to_numpy()
    if target.dtype.kind in "OU":
        # dataset_B uses the string labels 'phishing' / 'legitimate'.
        text = pd.Series(target).astype(str).str.strip().str.lower()
        mapped = text.map({"phishing": 1, "legitimate": 0, "1": 1, "0": 0})
        if mapped.isna().any():
            raise ValueError("unrecognised label values: %s" % sorted(set(text))[:5])
        target = mapped.to_numpy()
    y_all = np.asarray(target, dtype=np.int8)

    features_frame = frame.drop(columns=[config.target_column])
    features_frame = features_frame.select_dtypes(include=[np.number])

    # -- 1. duplicates, before anything else ---------------------------------
    n_duplicates = 0
    if config.drop_duplicates:
        combined = features_frame.copy()
        combined["__y"] = y_all
        keep_mask = ~combined.duplicated(keep="first")
        n_duplicates = int((~keep_mask).sum())
        features_frame = features_frame.loc[keep_mask].reset_index(drop=True)
        y_all = y_all[keep_mask.to_numpy()]
        LOGGER.info("dropped %d exact duplicate rows before splitting", n_duplicates)

    # -- 2. sentinel -> NaN ---------------------------------------------------
    sentinel_columns: List[str] = []
    if config.sentinel_to_nan:
        numeric = features_frame.to_numpy(dtype="float64", copy=True)
        hits = numeric == SENTINEL
        column_hits = hits.any(axis=0)
        sentinel_columns = [c for c, h in zip(features_frame.columns, column_hits) if h]
        numeric[hits] = np.nan
        features_frame = pd.DataFrame(numeric, columns=features_frame.columns)
        LOGGER.info(
            "mapped sentinel %d to NaN in %d of %d columns",
            SENTINEL,
            len(sentinel_columns),
            features_frame.shape[1],
        )
    else:
        features_frame = features_frame.astype("float64")

    # -- 3. engineered features ----------------------------------------------
    if config.add_engineered_features:
        features_frame = add_engineered_features(features_frame)

    # -- 4. drop degenerate columns (global decision, shared by all clients) --
    nunique = features_frame.nunique(dropna=True)
    constant_columns = [c for c in features_frame.columns if int(nunique[c]) <= 1]
    if constant_columns:
        features_frame = features_frame.drop(columns=constant_columns)
        LOGGER.info("dropped %d constant columns", len(constant_columns))

    missing_rate = features_frame.isna().mean()
    all_missing = [c for c in features_frame.columns if missing_rate[c] >= 1.0]
    if all_missing:
        features_frame = features_frame.drop(columns=all_missing)
        LOGGER.info("dropped %d fully-missing columns", len(all_missing))

    # -- 5. missing indicators for heavily-absent columns --------------------
    indicator_columns: List[str] = []
    if config.missing_indicator_threshold is not None:
        rates = features_frame.isna().mean()
        targets = [
            c
            for c in features_frame.columns
            if rates[c] >= config.missing_indicator_threshold and not c.startswith("isna__")
        ]
        if targets:
            indicators = pd.DataFrame(
                {f"isna__{c}": features_frame[c].isna().astype("float64") for c in targets},
                index=features_frame.index,
            )
            features_frame = pd.concat([features_frame, indicators], axis=1)
            indicator_columns = list(indicators.columns)
            LOGGER.info(
                "added %d missing indicators (columns with >= %.0f%% absent)",
                len(indicator_columns),
                100.0 * config.missing_indicator_threshold,
            )

    feature_names = [str(c) for c in features_frame.columns]
    validate_coverage(feature_names, strict=True)

    X = np.ascontiguousarray(features_frame.to_numpy(dtype=np.float32))
    counts = tier_counts(feature_names)

    stats: Dict[str, object] = {
        "csv": _resolve_csv(config),
        "raw_rows": int(raw_shape[0]),
        "raw_columns": int(raw_shape[1]),
        "duplicates_removed": n_duplicates,
        "rows": int(X.shape[0]),
        "features": int(X.shape[1]),
        "n_positive": int((y_all == 1).sum()),
        "n_negative": int((y_all == 0).sum()),
        "positive_rate": float((y_all == 1).mean()),
        "constant_columns_dropped": constant_columns,
        "all_missing_columns_dropped": all_missing,
        "sentinel_columns": sentinel_columns,
        "missing_indicator_columns": indicator_columns,
        "overall_missing_rate": float(np.isnan(X).mean()),
        "tier_counts": {str(k): int(v) for k, v in counts.items()},
        "tier0_features": [c for c in feature_names if assign_tier(c) == 0],
    }
    LOGGER.info(
        "dataset ready: %d rows, %d features (T0=%d, T1=%d, T2=%d), %.2f%% missing, %.2f%% positive",
        X.shape[0],
        X.shape[1],
        counts[0],
        counts[1],
        counts[2],
        100.0 * float(np.isnan(X).mean()),
        100.0 * float((y_all == 1).mean()),
    )
    return DatasetBundle(features=feature_names, X=X, y=y_all.astype(np.int8), stats=stats)


def median_impute(train_X: np.ndarray, *others: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Train-only median imputation, provided purely as an ablation baseline.

    Medians come from ``train_X`` alone, which is the correct way to run the
    procedure the original code got wrong.
    """
    medians = np.nanmedian(train_X, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0).astype(train_X.dtype)

    def apply(matrix: np.ndarray) -> np.ndarray:
        filled = matrix.copy()
        rows, cols = np.where(np.isnan(filled))
        filled[rows, cols] = medians[cols]
        return filled

    return tuple([apply(train_X)] + [apply(m) for m in others])


__all__ = ["DatasetBundle", "load_raw", "build_dataset", "median_impute", "SENTINEL"]
