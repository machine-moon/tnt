"""ImageNet-C weather dataset supporting JPEG and packed npy layouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from tnt_pytorch.config import IMAGENET_C_WEATHER, Order
from tnt_pytorch.data.indexing import manifest_hash
from tnt_pytorch.data.layouts import resolve_layout
from tnt_pytorch.data.transforms import build_transform


class ImageNetC(Dataset[tuple[Tensor, int]]):
    """ImageNet-C weather reader supporting the official JPEG and npy layouts."""

    def __init__(
        self,
        root: str | Path,
        *,
        corruption: str,
        severity: int,
        order: Order = "sequential",
        seed: int = 0,
        num_examples: int | None = None,
        normalize: str | None = None,
        mean: tuple[float, ...] | None = None,
        std: tuple[float, ...] | None = None,
        resize_size: int | None = None,
        crop_size: int | None = None,
    ) -> None:
        if corruption not in IMAGENET_C_WEATHER:
            raise ValueError(f"only weather corruptions are supported: {IMAGENET_C_WEATHER}")
        if isinstance(severity, bool) or not isinstance(severity, int) or not 1 <= severity <= 5:
            raise ValueError("severity must be an integer in [1, 5]")

        self.corruption = corruption
        self.severity = severity
        self.order = order
        self.seed = seed
        self.transform = build_transform(normalize, mean=mean, std=std, resize_size=resize_size, crop_size=crop_size)

        resolved = resolve_layout(
            Path(root),
            corruption=corruption,
            severity=severity,
            order=order,
            seed=seed,
            num_examples=num_examples,
        )
        self.layout = resolved.kind
        self.image_path = resolved.image_path
        self._paths = resolved.paths
        self._labels = resolved.labels
        self._global_indices = resolved.global_indices
        self._images: np.ndarray | None = None

    @property
    def labels(self) -> np.ndarray:
        """Selected labels in dataset order."""
        return self._labels

    def _image_array(self) -> np.ndarray:
        if self._images is None:
            self._images = np.load(self.image_path, mmap_mode="r", allow_pickle=False)
        return self._images

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_images"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._images = None

    def __len__(self) -> int:
        return int(self._global_indices.size) if self.layout == "npy" else len(self._paths)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        if self.layout == "npy":
            image: Any = np.asarray(self._image_array()[int(self._global_indices[index])])
        else:
            with Image.open(self._paths[index]) as handle:
                image = handle.convert("RGB")
                image.load()
        return self.transform(image), int(self._labels[index])

    @property
    def manifest(self) -> str:
        return manifest_hash(
            [
                f"layout={self.layout}",
                f"corruption={self.corruption}",
                f"severity={self.severity}",
                f"order={self.order}",
                f"seed={self.seed}",
                f"size={len(self)}",
            ]
        )


def build_dataset(
    root: str | Path,
    *,
    corruption: str,
    severity: int,
    order: Order = "sequential",
    seed: int = 0,
    num_examples: int | None = None,
    **transform: Any,
) -> ImageNetC:
    """Build a deterministic ImageNet-C weather dataset."""
    return ImageNetC(
        root,
        corruption=corruption,
        severity=severity,
        order=order,
        seed=seed,
        num_examples=num_examples,
        **transform,
    )


__all__ = ["ImageNetC", "build_dataset"]
