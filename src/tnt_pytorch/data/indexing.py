"""Deterministic subset selection and dataset manifests."""

from __future__ import annotations

import hashlib

import numpy as np

from tnt_pytorch.config import Order


def make_indices(
    size: int,
    *,
    order: Order = "sequential",
    seed: int = 0,
    num_examples: int | None = None,
) -> np.ndarray:
    """Select an evenly spaced subset, optionally shuffled with a seeded PRNG.

    The subset is fixed across seeds so seed variance reflects adaptation order rather
    than a different slice of the test set.
    """
    if size < 1:
        raise ValueError("size must be positive")
    if order not in ("sequential", "shuffle"):
        raise ValueError("order must be sequential or shuffle")

    count = size if num_examples is None else num_examples
    if not isinstance(count, int) or isinstance(count, bool) or count < 1 or count > size:
        raise ValueError("num_examples must be a positive integer no larger than the split")

    subset = np.linspace(0, size - 1, count, dtype=np.int64)
    if order == "sequential":
        return subset
    return subset[np.random.default_rng(seed).permutation(count)]


def manifest_hash(entries: list[str]) -> str:
    """Stable hash of dataset identity fields, independent of iteration order."""
    digest = hashlib.sha256()
    for entry in sorted(entries):
        digest.update(entry.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


__all__ = ["make_indices", "manifest_hash"]
