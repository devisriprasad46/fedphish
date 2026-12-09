"""Console + file logging with a compact, readable format."""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

_CONFIGURED = False
_LOGGER_NAME = "fedphish"


class _Formatter(logging.Formatter):
    """``[mm:ss] LEVEL  message`` with elapsed-time stamps."""

    def __init__(self) -> None:
        super().__init__()
        self._t0 = time.time()

    def format(self, record: logging.LogRecord) -> str:
        elapsed = time.time() - self._t0
        stamp = f"{int(elapsed // 60):02d}:{elapsed % 60:05.2f}"
        level = record.levelname[0]
        return f"[{stamp}] {level}  {record.getMessage()}"


def setup_logging(log_file: Optional[Path] = None, verbose: bool = True) -> logging.Logger:
    """Configure and return the project logger.  Safe to call more than once."""
    global _CONFIGURED
    logger = logging.getLogger(_LOGGER_NAME)
    if _CONFIGURED:
        return logger

    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False

    stream = logging.StreamHandler(sys.stdout)
    stream.setLevel(logging.DEBUG if verbose else logging.INFO)
    stream.setFormatter(_Formatter())
    logger.addHandler(stream)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(_Formatter())
        logger.addHandler(file_handler)

    _CONFIGURED = True
    return logger


def get_logger() -> logging.Logger:
    """Return the project logger, configuring a console-only one if needed."""
    if not _CONFIGURED:
        return setup_logging()
    return logging.getLogger(_LOGGER_NAME)


def banner(text: str, char: str = "=", width: int = 78) -> None:
    """Print a section banner."""
    log = get_logger()
    log.info(char * width)
    log.info(text)
    log.info(char * width)


def rule(text: str = "", width: int = 78) -> None:
    """Print a light-weight sub-section rule."""
    log = get_logger()
    if text:
        pad = max(0, width - len(text) - 4)
        log.info(f"-- {text} " + "-" * pad)
    else:
        log.info("-" * width)


@contextmanager
def timed(label: str) -> Iterator[dict]:
    """Context manager that logs and records wall-clock duration.

    >>> with timed("training") as t:
    ...     train()
    >>> t["seconds"]
    """
    log = get_logger()
    log.info(f"-> {label} ...")
    holder: dict = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield holder
    finally:
        holder["seconds"] = time.perf_counter() - start
        log.info(f"<- {label} done in {holder['seconds']:.2f}s")


__all__ = ["setup_logging", "get_logger", "banner", "rule", "timed"]
