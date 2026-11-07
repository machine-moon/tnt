"""ImageNet-C weather cells in the official JPEG layout, read in a seeded order."""

import os
from pathlib import Path

import numpy as np
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from tnt._validate import check, check_int, check_type
from tnt.data._transforms import Preprocess

CORRUPTIONS: tuple[str, ...] = ("snow", "frost", "fog", "brightness")
SEVERITIES: tuple[int, ...] = (1, 2, 3, 4, 5)
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def stream_order(size: int, seed: int | None) -> np.ndarray:
    """Return the order in which a cell's images are streamed.

    Args:
        size: Number of images in the cell.
        seed: Seed of a numpy default_rng permutation, or None for on-disk (class-sorted) order.

    Returns:
        Image indices.

    Raises:
        TypeError: If size or seed is not an integer.
        ValueError: If size is not positive or seed is negative.
    """
    check_int(size, "size", minimum=1)
    if seed is None:
        return np.arange(size, dtype=np.int64)
    check_int(seed, "seed", minimum=0)
    return np.random.default_rng(seed).permutation(size).astype(np.int64)


class ImageNetC(Dataset[tuple[Tensor, int]]):
    """One ImageNet-C weather cell, root/corruption/severity/wnid/image.

    Labels are the indices of the sorted class folders; images are sorted by file name, then permuted
    by stream_order.

    Args:
        root: Directory holding the corruption folders, directly or under ImageNet-C/.
        corruption: One of CORRUPTIONS.
        severity: One of SEVERITIES.
        preprocess: Image transform.
        seed: Stream-order seed, or None for on-disk order.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the corruption or severity is unknown.
        FileNotFoundError: If the cell is missing or empty.
    """

    def __init__(
        self, root: str | Path, corruption: str, severity: int, *, preprocess: Preprocess, seed: int | None
    ) -> None:
        check_type(preprocess, Preprocess, "preprocess")
        check(corruption in CORRUPTIONS, f"corruption must be one of {CORRUPTIONS}, got {corruption!r}")
        check(check_int(severity, "severity") in SEVERITIES, f"severity must be one of {SEVERITIES}, got {severity}")
        base = Path(root)
        directory = (base / "ImageNet-C" if (base / "ImageNet-C").is_dir() else base) / corruption / str(severity)
        if not directory.is_dir():
            raise FileNotFoundError(f"missing ImageNet-C cell {directory} (download it with data/download.sh)")
        paths: list[str] = []
        labels: list[int] = []
        for label, class_directory in enumerate(_sorted(directory, directories=True)):
            files = _sorted(Path(class_directory), directories=False)
            paths += files
            labels += [label] * len(files)
        if not paths:
            raise FileNotFoundError(f"no images in {directory}")
        order = stream_order(len(paths), seed)
        self._paths = [paths[index] for index in order]
        self._labels = np.asarray(labels, dtype=np.int64)[order]
        self._preprocess = preprocess

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        with Image.open(self._paths[index]) as image:
            return self._preprocess(image.convert("RGB")), int(self._labels[index])


def _sorted(directory: Path, *, directories: bool) -> list[str]:
    with os.scandir(directory) as entries:
        if directories:
            found = [entry.path for entry in entries if entry.is_dir()]
        else:
            found = [
                entry.path for entry in entries if entry.is_file() and entry.name.lower().endswith(_IMAGE_SUFFIXES)
            ]
    return sorted(found, key=os.path.basename)
