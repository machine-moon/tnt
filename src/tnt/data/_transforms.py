"""Deterministic image preprocessing."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from tnt._validate import check, check_int


@dataclass(frozen=True, slots=True)
class Preprocess:
    """Turn an RGB image into a normalized (3, size, size) float tensor.

    An image already size x size is used as is. Any other image is resized on its shorter side to
    resize_size (bicubic) and center-cropped, the timm evaluation recipe.

    Attributes:
        size: Square output resolution.
        resize_size: Shorter side before the crop.
        mean: Per-channel normalization mean.
        std: Per-channel normalization standard deviation.

    Raises:
        TypeError: If size or resize_size is not an integer.
        ValueError: If a size is invalid or mean and std are not three positive channels.
    """

    size: int
    resize_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    def __post_init__(self) -> None:
        check_int(self.size, "size", minimum=1)
        check_int(self.resize_size, "resize_size", minimum=self.size)
        check(len(self.mean) == len(self.std) == 3 and min(self.std) > 0, "mean and std need 3 channels, std > 0")

    def __call__(self, image: Image.Image) -> Tensor:
        """Transform one image.

        Args:
            image: A PIL image.

        Returns:
            The normalized tensor.
        """
        if image.size != (self.size, self.size):
            image = self._resize_and_crop(image)
        tensor = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.uint8)).permute(2, 0, 1).float() / 255.0
        return (tensor - torch.tensor(self.mean).view(3, 1, 1)) / torch.tensor(self.std).view(3, 1, 1)

    def _resize_and_crop(self, image: Image.Image) -> Image.Image:
        scale = self.resize_size / min(image.size)
        width, height = (max(self.size, round(side * scale)) for side in image.size)
        image = image.resize((width, height), Image.Resampling.BICUBIC)
        left, top = (width - self.size) // 2, (height - self.size) // 2
        return image.crop((left, top, left + self.size, top + self.size))
