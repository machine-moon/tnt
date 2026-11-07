"""Safe tar extraction."""

from __future__ import annotations

import tarfile
from pathlib import Path


def safe_extract(archive: str | Path, destination: str | Path) -> None:
    """Extract a tar archive while rejecting paths outside the destination."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as handle:
        for member in handle.getmembers():
            target = (destination / member.name).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"unsafe path in archive: {member.name}")
        handle.extractall(destination, filter="data")


__all__ = ["safe_extract"]
