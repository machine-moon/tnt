"""Checksum helpers for downloaded archives."""

from __future__ import annotations

import hashlib
from pathlib import Path


def md5sum(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Return the MD5 digest of a file."""
    digest = hashlib.md5()  # noqa: S324 - Zenodo publishes MD5 checksums
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_md5(path: str | Path, expected: str) -> None:
    """Raise when a file's MD5 does not match ``expected``."""
    actual = md5sum(path)
    if actual.lower() != expected.lower():
        raise ValueError(f"checksum mismatch for {path}: expected {expected}, got {actual}")


__all__ = ["md5sum", "verify_md5"]
