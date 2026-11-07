"""Synthetic ImageNet-C weather fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def write_imagenet_c(
    root: Path,
    *,
    corruption: str = "fog",
    severity: int = 5,
    images_per_class: int = 2,
) -> Path:
    base = root / "ImageNet-C" / corruption / str(severity)
    for class_index, class_name in enumerate(("n01440764", "n01443537")):
        class_dir = base / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for image_index in range(images_per_class):
            array = np.full((16, 16, 3), class_index + 1, dtype=np.uint8)
            Image.fromarray(array).save(class_dir / f"image_{image_index}.JPEG")
    return root / "ImageNet-C"


def write_imagenet_c_npy(root: Path, *, corruption: str = "fog", samples_per_severity: int = 3) -> Path:
    base = root / "ImageNet-C"
    base.mkdir(parents=True, exist_ok=True)
    images = np.zeros((samples_per_severity * 5, 16, 16, 3), dtype=np.uint8)
    for severity in range(5):
        images[severity * samples_per_severity : (severity + 1) * samples_per_severity] = severity + 1
    np.save(base / f"{corruption}.npy", images)
    labels = np.arange(samples_per_severity, dtype=np.int64) % 1000
    np.save(base / "labels.npy", np.tile(labels, 5))
    return base
