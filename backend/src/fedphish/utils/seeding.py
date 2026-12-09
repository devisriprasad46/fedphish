"""Deterministic random-number handling.

Every stochastic component in this project draws from an explicitly seeded
:class:`numpy.random.Generator` obtained here.  There are no calls to the global
``numpy.random`` state anywhere in the codebase, which is what makes the reported
numbers exactly reproducible.
"""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed the stdlib, hash randomisation and NumPy legacy global state."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))


def rng(seed: int, *tags: object) -> np.random.Generator:
    """Return an independent generator derived from ``seed`` and ``tags``.

    Deriving a distinct stream per component (rather than sharing one global
    generator) means adding or removing an experiment cannot change the numbers
    produced by any other experiment.

    >>> rng(0, "partition", 3).integers(0, 10)
    """
    if tags:
        payload = "|".join(str(t) for t in tags).encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        offset = int.from_bytes(digest, "little")
        seed = (int(seed) * 1_000_003 + offset) % (2**63 - 1)
    return np.random.default_rng(int(seed))


__all__ = ["seed_everything", "rng"]
