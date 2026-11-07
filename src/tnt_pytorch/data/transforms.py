"""Image decoding, resizing, and normalization."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import Tensor

_MEAN_STD = {"imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))}


def _to_tensor(image: np.ndarray | Image.Image) -> Tensor:
    array = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected HWC image, got {array.shape}")
    return torch.from_numpy(np.array(array, copy=True, order="C")).permute(2, 0, 1).float().div_(255.0)


def _resize_center_crop(image: np.ndarray | Image.Image, resize_size: int, crop_size: int) -> Image.Image:
    picture = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    picture = picture.convert("RGB")
    width, height = picture.size
    scale = resize_size / min(width, height)
    new_width = max(crop_size, round(width * scale))
    new_height = max(crop_size, round(height * scale))
    picture = picture.resize((new_width, new_height), Image.Resampling.BICUBIC)
    left = (new_width - crop_size) // 2
    top = (new_height - crop_size) // 2
    return picture.crop((left, top, left + crop_size, top + crop_size))


class ImageTransform:
    """Picklable deterministic resize/crop/normalize transform."""

    def __init__(
        self,
        normalize: str | None,
        *,
        mean: tuple[float, ...] | None = None,
        std: tuple[float, ...] | None = None,
        resize_size: int | None = None,
        crop_size: int | None = None,
    ) -> None:
        if (mean is None) != (std is None):
            raise ValueError("mean and std must be provided together")
        if normalize not in (None, "none", "imagenet"):
            raise ValueError("normalize must be none or imagenet")

        self.stats: tuple[tuple[float, ...], tuple[float, ...]] | None = (
            (mean, std) if mean is not None and std is not None else _MEAN_STD.get(normalize or "")
        )
        self.resize_size = resize_size
        self.crop_size = crop_size

    def __call__(self, image: np.ndarray | Image.Image) -> Tensor:
        if self.crop_size is not None:
            image = _resize_center_crop(image, self.resize_size or self.crop_size, self.crop_size)
        tensor = _to_tensor(image)
        if self.stats is None:
            return tensor

        mean_tensor = torch.tensor(self.stats[0], dtype=tensor.dtype).view(-1, 1, 1)
        std_tensor = torch.tensor(self.stats[1], dtype=tensor.dtype).view(-1, 1, 1)
        return (tensor - mean_tensor) / std_tensor


def build_transform(
    normalize: str | None,
    *,
    mean: tuple[float, ...] | None = None,
    std: tuple[float, ...] | None = None,
    resize_size: int | None = None,
    crop_size: int | None = None,
) -> ImageTransform:
    """Build a picklable transform for a model's preprocessing recipe."""
    return ImageTransform(normalize, mean=mean, std=std, resize_size=resize_size, crop_size=crop_size)


__all__ = ["ImageTransform", "build_transform"]
