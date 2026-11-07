"""Dataset layout discovery for JPEG, flat, and packed npy roots."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tnt_pytorch.config import IMAGENET_C_WEATHER, Order
from tnt_pytorch.data.indexing import make_indices

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class Layout:
    """Resolved index and label mapping for one corruption/severity cell."""

    kind: str
    image_path: Path
    paths: tuple[Path, ...]
    labels: np.ndarray
    global_indices: np.ndarray


def resolve_layout(
    root: Path,
    *,
    corruption: str,
    severity: int,
    order: Order,
    seed: int,
    num_examples: int | None,
) -> Layout:
    """Resolve a root into a JPEG, flat, or packed-npy layout."""
    if corruption not in IMAGENET_C_WEATHER:
        raise ValueError(f"only weather corruptions are supported: {IMAGENET_C_WEATHER}")

    root = _base_directory(root)
    npy_path = root / f"{corruption}.npy"
    labels_path = root / "labels.npy"
    if npy_path.is_file() and labels_path.is_file():
        return _npy_layout(npy_path, labels_path, severity, order, seed, num_examples)

    severity_dir = root / corruption / str(severity)
    if not severity_dir.is_dir():
        raise FileNotFoundError(f"missing ImageNet-C data at {severity_dir}")

    class_dirs = _sorted_directories(severity_dir)
    if class_dirs:
        return _imagefolder_layout(severity_dir, class_dirs, order, seed, num_examples)
    return _flat_layout(severity_dir, labels_path, order, seed, num_examples)


def _npy_layout(
    npy_path: Path,
    labels_path: Path,
    severity: int,
    order: Order,
    seed: int,
    num_examples: int | None,
) -> Layout:
    images = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"{npy_path} must have shape (N, H, W, 3)")

    labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
    per_severity = images.shape[0] // 5
    if per_severity < 1 or labels.size < per_severity:
        raise ValueError("npy layout needs five severity blocks and matching labels")

    start = (severity - 1) * per_severity
    local = make_indices(per_severity, order=order, seed=seed, num_examples=num_examples)
    severity_labels = (
        np.asarray(labels[start : start + per_severity]) if labels.size >= start + per_severity else np.asarray(labels)
    )
    selected = severity_labels[local].astype(np.int64)
    _validate_labels(selected)
    return Layout(
        kind="npy",
        image_path=npy_path,
        paths=(),
        labels=selected,
        global_indices=start + local,
    )


def _imagefolder_layout(
    severity_dir: Path,
    class_dirs: list[Path],
    order: Order,
    seed: int,
    num_examples: int | None,
) -> Layout:
    class_to_index = {directory.name: index for index, directory in enumerate(class_dirs)}
    paths: list[Path] = []
    labels: list[int] = []
    for directory in class_dirs:
        for entry in _sorted_files(directory):
            paths.append(Path(entry))
            labels.append(class_to_index[directory.name])
    if not paths:
        raise FileNotFoundError("no ImageNet-C images found")

    indices = make_indices(len(paths), order=order, seed=seed, num_examples=num_examples)
    selected = np.asarray(labels, dtype=np.int64)[indices]
    _validate_labels(selected)
    return Layout(
        kind="imagefolder",
        image_path=severity_dir,
        paths=tuple(paths[int(index)] for index in indices),
        labels=selected,
        global_indices=indices,
    )


def _flat_layout(
    severity_dir: Path,
    labels_path: Path,
    order: Order,
    seed: int,
    num_examples: int | None,
) -> Layout:
    paths = [Path(entry) for entry in _sorted_files(severity_dir)]
    if not paths:
        raise FileNotFoundError(f"no images found in {severity_dir}")
    if not labels_path.is_file():
        raise FileNotFoundError(f"flat layout requires labels at {labels_path}")

    labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
    if labels.ndim != 1 or labels.size < len(paths):
        raise ValueError(f"{labels_path} must contain at least {len(paths)} labels")

    indices = make_indices(len(paths), order=order, seed=seed, num_examples=num_examples)
    selected = np.asarray(labels[: len(paths)])[indices].astype(np.int64)
    _validate_labels(selected)
    return Layout(
        kind="flat",
        image_path=severity_dir,
        paths=tuple(paths[int(index)] for index in indices),
        labels=selected,
        global_indices=indices,
    )


def _base_directory(root: Path) -> Path:
    nested = root / "ImageNet-C"
    if nested.is_dir():
        return nested
    if root.is_dir():
        return root
    raise FileNotFoundError(f"ImageNet-C directory not found at {root} or {nested}")


def _sorted_directories(directory: Path) -> list[Path]:
    """List subdirectories in name order without per-entry stat calls."""
    with os.scandir(directory) as entries:
        found = [Path(entry.path) for entry in entries if entry.is_dir(follow_symlinks=False)]
    return sorted(found, key=lambda path: path.name)


def _sorted_files(directory: Path) -> list[str]:
    """List image files in name order; ``DirEntry`` avoids a stat per file."""
    with os.scandir(directory) as entries:
        found = [
            entry.path
            for entry in entries
            if entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(_IMAGE_SUFFIXES)
        ]
    return sorted(found, key=lambda path: Path(path).name)


def _validate_labels(labels: np.ndarray) -> None:
    if np.any(labels < 0) or np.any(labels >= 1000):
        raise ValueError("ImageNet-C labels outside [0, 1000)")


__all__ = ["Layout", "resolve_layout"]
