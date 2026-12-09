"""Centralised, OS-agnostic path resolution for the FedPhish project.

Every path in this project is derived from :data:`PROJECT_ROOT`, which is
resolved from this file's location.  Nothing is ever hard-coded to an absolute
location, so the project runs unchanged from ``S:\\FedPhish``, ``/home/x/FedPhish``
or anywhere else.

Layout
------
::

    <PROJECT_ROOT>/
        data/raw/            input CSVs (shipped)
        data/processed/      cached splits + preprocessor state
        artifacts/
            models/          trained model bundles (.npz + .json)
            results/         per-experiment JSON results
            figures/         publication figures (PNG + PDF)
            tables/          LaTeX + CSV tables
            logs/            run logs
            dashboard/       the bundle the dashboard consumes
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Root resolution:  <root>/src/fedphish/paths.py  ->  parents[2] == <root>
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

SRC_DIR: Path = PROJECT_ROOT / "src"
CONFIG_DIR: Path = PROJECT_ROOT / "configs"
PAPER_DIR: Path = PROJECT_ROOT / "paper"

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

ARTIFACT_DIR: Path = PROJECT_ROOT / "artifacts"
MODEL_DIR: Path = ARTIFACT_DIR / "models"
RESULT_DIR: Path = ARTIFACT_DIR / "results"
FIGURE_DIR: Path = ARTIFACT_DIR / "figures"
TABLE_DIR: Path = ARTIFACT_DIR / "tables"
LOG_DIR: Path = ARTIFACT_DIR / "logs"
DASHBOARD_BUNDLE_DIR: Path = ARTIFACT_DIR / "dashboard"

# Canonical input files -------------------------------------------------------
PRIMARY_CSV: Path = RAW_DIR / "dataset_small.csv"
SECONDARY_CSV: Path = RAW_DIR / "dataset_B_05_2020.csv"

_ALL_OUTPUT_DIRS = (
    PROCESSED_DIR,
    ARTIFACT_DIR,
    MODEL_DIR,
    RESULT_DIR,
    FIGURE_DIR,
    TABLE_DIR,
    LOG_DIR,
    DASHBOARD_BUNDLE_DIR,
)


def ensure_dirs() -> None:
    """Create every output directory.  Idempotent; safe to call repeatedly."""
    for directory in _ALL_OUTPUT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def result_path(name: str) -> Path:
    """Return ``artifacts/results/<name>.json``."""
    return RESULT_DIR / f"{name}.json"


def figure_path(name: str, ext: str = "png") -> Path:
    """Return ``artifacts/figures/<name>.<ext>``."""
    return FIGURE_DIR / f"{name}.{ext}"


def table_path(name: str, ext: str = "tex") -> Path:
    """Return ``artifacts/tables/<name>.<ext>``."""
    return TABLE_DIR / f"{name}.{ext}"


def model_path(name: str) -> Path:
    """Return ``artifacts/models/<name>``."""
    return MODEL_DIR / name


def describe() -> str:
    """Human-readable dump of every resolved path (used by ``--check`` runs)."""
    rows = [
        ("PROJECT_ROOT", PROJECT_ROOT),
        ("raw data", RAW_DIR),
        ("primary CSV", PRIMARY_CSV),
        ("secondary CSV", SECONDARY_CSV),
        ("processed", PROCESSED_DIR),
        ("models", MODEL_DIR),
        ("results", RESULT_DIR),
        ("figures", FIGURE_DIR),
        ("tables", TABLE_DIR),
        ("logs", LOG_DIR),
        ("dashboard bundle", DASHBOARD_BUNDLE_DIR),
    ]
    width = max(len(label) for label, _ in rows)
    lines = []
    for label, value in rows:
        exists = "" if not isinstance(value, Path) or value.suffix == "" else (
            "  [OK]" if value.exists() else "  [MISSING]"
        )
        lines.append(f"  {label:<{width}} : {value}{exists}")
    return "\n".join(lines)


__all__ = [
    "PROJECT_ROOT",
    "SRC_DIR",
    "CONFIG_DIR",
    "PAPER_DIR",
    "DATA_DIR",
    "RAW_DIR",
    "PROCESSED_DIR",
    "ARTIFACT_DIR",
    "MODEL_DIR",
    "RESULT_DIR",
    "FIGURE_DIR",
    "TABLE_DIR",
    "LOG_DIR",
    "DASHBOARD_BUNDLE_DIR",
    "PRIMARY_CSV",
    "SECONDARY_CSV",
    "ensure_dirs",
    "result_path",
    "figure_path",
    "table_path",
    "model_path",
    "describe",
]
