"""Artifact I/O: JSON results, CSV tables and run manifests.

Everything the pipeline produces is written as plain JSON or CSV. No pickle is
used anywhere, for three reasons: results stay readable and diffable, the
dashboard can load them without importing the training code, and loading an
artifact can never execute code.

A run manifest records the environment, configuration and per-experiment status,
so every figure in the paper can be traced back to the exact run that produced it.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from fedphish.paths import RESULT_DIR, TABLE_DIR, ensure_dirs
from fedphish.utils.logging_utils import get_logger

LOGGER = get_logger()


def _default(obj: Any) -> Any:
    """JSON encoder for NumPy scalars, arrays and non-finite floats."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serialisable")


def _sanitize(value: Any) -> Any:
    """Replace non-finite floats so the JSON stays strictly valid."""
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    return value


def save_json(payload: Any, name: str, directory: Optional[Path] = None) -> Path:
    """Write ``payload`` to ``<results>/<name>.json`` and return the path."""
    ensure_dirs()
    target_dir = Path(directory) if directory is not None else RESULT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / (name if name.endswith(".json") else f"{name}.json")
    text = json.dumps(_sanitize(payload), indent=2, default=_default, allow_nan=False)
    target.write_text(text, encoding="utf-8")
    LOGGER.info("wrote %s (%.1f KB)", target.name, target.stat().st_size / 1024.0)
    return target


def load_json(name: str, directory: Optional[Path] = None) -> Optional[Any]:
    """Load a results JSON file, returning ``None`` when it does not exist."""
    target_dir = Path(directory) if directory is not None else RESULT_DIR
    target = target_dir / (name if name.endswith(".json") else f"{name}.json")
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        LOGGER.warning("could not parse %s: %s", target.name, error)
        return None


def result_exists(name: str) -> bool:
    """True when a completed result artifact is already on disk.

    Used by ``--resume`` so an interrupted run continues instead of restarting.
    """
    payload = load_json(name)
    return bool(payload) and not isinstance(payload, str)


def save_csv(rows: Sequence[Dict[str, Any]], name: str, directory: Optional[Path] = None) -> Optional[Path]:
    """Write a list of flat dictionaries as CSV, unioning keys across rows."""
    if not rows:
        LOGGER.warning("no rows to write for %s", name)
        return None
    ensure_dirs()
    target_dir = Path(directory) if directory is not None else TABLE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / (name if name.endswith(".csv") else f"{name}.csv")

    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _flatten_cell(row.get(k)) for k in fieldnames})
    LOGGER.info("wrote %s (%d rows x %d columns)", target.name, len(rows), len(fieldnames))
    return target


def _flatten_cell(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return "; ".join(str(_flatten_cell(v)) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, default=_default)
    if isinstance(value, float):
        return "" if not np.isfinite(value) else value
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return _default(value)
    return value


def environment_report() -> Dict[str, object]:
    """Capture the software environment for the reproducibility appendix."""
    packages: Dict[str, str] = {}
    for module_name in ("numpy", "pandas", "matplotlib", "scipy", "sklearn", "lightgbm", "xgboost", "streamlit", "plotly"):
        try:
            module = __import__(module_name)
            packages[module_name] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            packages[module_name] = "not installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "packages": packages,
    }


class RunManifest:
    """Records what ran, how long it took and whether it succeeded."""

    def __init__(self, profile: str, config: Optional[Dict[str, object]] = None) -> None:
        self.profile = profile
        self.config = config or {}
        self.started_at = time.time()
        self.entries: List[Dict[str, object]] = []

    def record(
        self,
        stage: str,
        status: str,
        seconds: float,
        detail: Optional[Dict[str, object]] = None,
    ) -> None:
        self.entries.append(
            {
                "stage": stage,
                "status": status,
                "seconds": round(float(seconds), 2),
                "detail": detail or {},
            }
        )

    def save(self) -> Path:
        payload = {
            "profile": self.profile,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started_at)),
            "total_seconds": round(time.time() - self.started_at, 2),
            "environment": environment_report(),
            "config": self.config,
            "stages": self.entries,
            "n_succeeded": sum(1 for e in self.entries if e["status"] == "ok"),
            "n_failed": sum(1 for e in self.entries if e["status"] == "failed"),
            "n_skipped": sum(1 for e in self.entries if e["status"] == "skipped"),
        }
        return save_json(payload, "run_manifest")


__all__ = [
    "RunManifest",
    "environment_report",
    "load_json",
    "result_exists",
    "save_csv",
    "save_json",
]
