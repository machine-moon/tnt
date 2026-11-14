"""ImageNet-C weather reader, seeded ordering, preprocessing, and loaders.

Supported on-disk layouts (``root`` is the folder that contains ``ImageNet-C/``; a path that
already points at ``ImageNet-C/`` also works):

    <root>/ImageNet-C/<corruption>/<severity>/<wnid>/*.JPEG
    <root>/ImageNet-C/<corruption>/<severity>/*.JPEG + labels.npy
    <root>/ImageNet-C/<corruption>.npy + labels.npy      (five severities stacked in order 1..5)

Class labels for the folder layout are the index of the sorted wnid directory names, which equals
the standard ImageNet-1k index when all 1000 class folders are present.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvf

from tnt_pytorch.config import IMAGENET_C_WEATHER
from tnt_pytorch.device import pin_memory

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}
_SEVERITIES = (1, 2, 3, 4, 5)


class ImageNetC(Dataset):
    """One ImageNet-C weather corruption at one severity.

    Without a transform, items are ``(float tensor in [0, 1] of shape 3xHxW, int label)``. A transform
    receives a uint8 ``HxWx3`` numpy array.
    """

    def __init__(
        self,
        root: str | Path,
        corruption: str,
        severity: int,
        transform: Callable[[Any], Tensor] | None = None,
    ) -> None:
        if corruption not in IMAGENET_C_WEATHER:
            raise ValueError(
                f"only ImageNet-C weather corruptions are supported, got {corruption!r}; "
                f"expected one of {list(IMAGENET_C_WEATHER)}"
            )
        if isinstance(severity, bool) or severity not in _SEVERITIES:
            raise ValueError(f"severity must be one of {list(_SEVERITIES)}, got {severity!r}")
        self.corruption = corruption
        self.severity = severity
        self.transform = transform
        base = _resolve_base(Path(root))
        self.base = base
        self._paths: list[Path] = []
        self._array: np.ndarray | None = None
        self._offset = 0
        severity_dir = base / corruption / str(severity)
        npy_file = base / f"{corruption}.npy"
        if severity_dir.is_dir():
            self._labels = self._index_files(severity_dir)
        elif npy_file.is_file():
            self._labels = self._index_npy(base, npy_file)
        else:
            raise FileNotFoundError(
                f"no ImageNet-C data for {corruption}/{severity}: looked for {severity_dir} and {npy_file}"
            )

    def _index_files(self, severity_dir: Path) -> list[int]:
        class_dirs = sorted(path for path in severity_dir.iterdir() if path.is_dir())
        labels: list[int] = []
        if class_dirs:
            for class_index, class_dir in enumerate(class_dirs):
                for path in sorted(class_dir.iterdir()):
                    if path.suffix.lower() in _IMAGE_SUFFIXES:
                        self._paths.append(path)
                        labels.append(class_index)
            return labels
        self._paths = sorted(path for path in severity_dir.iterdir() if path.suffix.lower() in _IMAGE_SUFFIXES)
        label_file = severity_dir / "labels.npy"
        if not label_file.is_file():
            raise FileNotFoundError(f"{severity_dir} has images but no class folders or labels.npy")
        labels = [int(value) for value in np.load(label_file)]
        if len(labels) != len(self._paths):
            raise ValueError(f"{label_file} has {len(labels)} labels for {len(self._paths)} images")
        return labels

    def _index_npy(self, base: Path, npy_file: Path) -> list[int]:
        array = np.load(npy_file, mmap_mode="r")
        if array.ndim != 4 or array.shape[0] % len(_SEVERITIES) != 0:
            raise ValueError(f"{npy_file} must be N x H x W x 3 with N divisible by 5, got {array.shape}")
        per_severity = array.shape[0] // len(_SEVERITIES)
        label_file = base / "labels.npy"
        if not label_file.is_file():
            raise FileNotFoundError(f"{npy_file} needs {label_file}")
        all_labels = np.load(label_file)
        offset = (self.severity - 1) * per_severity
        if len(all_labels) == array.shape[0]:
            labels = all_labels[offset : offset + per_severity]
        elif len(all_labels) == per_severity:
            labels = all_labels
        else:
            raise ValueError(f"{label_file} has {len(all_labels)} labels; expected {array.shape[0]} or {per_severity}")
        self._array = array
        self._offset = offset
        return [int(value) for value in labels]

    def __len__(self) -> int:
        return len(self._labels)

    def sample_id(self, index: int) -> str:
        """Stable identifier of one sample, used for run manifests."""
        if self._array is not None:
            return f"{self.corruption}.npy[{self._offset + index}]"
        return self._paths[index].relative_to(self.base).as_posix()

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        length = len(self)
        if index < 0:
            index += length
        if not 0 <= index < length:
            raise IndexError(index)
        if self._array is not None:
            array = np.array(self._array[self._offset + index])
        else:
            with Image.open(self._paths[index]) as handle:
                array = np.asarray(handle.convert("RGB"))
        if self.transform is not None:
            image = self.transform(array)
        else:
            image = torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).float().div(255.0)
        return image, self._labels[index]


class OrderedSubset(Dataset):
    """A dataset viewed through an explicit, seeded index array, with a reproducible manifest."""

    def __init__(self, dataset: ImageNetC, indices: Sequence[int] | np.ndarray, *, description: str) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        digest = hashlib.sha256()
        for index in self.indices:
            digest.update(dataset.sample_id(int(index)).encode())
            digest.update(b"\0")
        self.manifest = f"{description};n={len(self.indices)};sha256={digest.hexdigest()[:16]}"

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        return self.dataset[int(self.indices[index])]


def build_transform(
    normalize: str | None,
    *,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    resize_size: int | None = None,
    crop_size: int | None = None,
    keep_native_size: bool = True,
) -> Callable[[Any], Tensor]:
    """Build ``uint8 HxWx3 array (or PIL image) -> normalized float tensor``.

    Explicit ``mean``/``std`` win over the named ``normalize`` preset. When ``resize_size`` and
    ``crop_size`` are set, the shorter side is resized (bicubic) and center-cropped, timm style.
    ImageNet-C images are already 224x224 center crops, so with ``keep_native_size`` an image that
    already has the crop size is left untouched instead of being upscaled and cropped a second time.
    """
    if mean is not None or std is not None:
        if mean is None or std is None:
            raise ValueError("mean and std must be given together")
        stats: tuple[tuple[float, ...], tuple[float, ...]] | None = (tuple(mean), tuple(std))
    elif normalize is None or normalize == "none":
        stats = None
    elif normalize == "imagenet":
        stats = (IMAGENET_MEAN, IMAGENET_STD)
    else:
        raise ValueError(f"unknown normalize {normalize!r}; expected 'imagenet', 'none', or None")

    return partial(
        _transform_image, stats=stats, resize_size=resize_size, crop_size=crop_size, keep_native_size=keep_native_size
    )


def _transform_image(
    image: Any,
    *,
    stats: tuple[tuple[float, ...], tuple[float, ...]] | None,
    resize_size: int | None,
    crop_size: int | None,
    keep_native_size: bool,
) -> Tensor:
    # torchvision's functional ops accept PIL images but are annotated for tensors only.
    pil: Any = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
    native = crop_size is not None and pil.size == (crop_size, crop_size)
    if not (keep_native_size and native):
        if resize_size is not None:
            pil = tvf.resize(pil, [resize_size], interpolation=InterpolationMode.BICUBIC)
        if crop_size is not None:
            pil = tvf.center_crop(pil, [crop_size])
    tensor = tvf.to_tensor(cast(Any, pil))
    if stats is not None:
        tensor = tvf.normalize(tensor, list(stats[0]), list(stats[1]))
    return tensor


def build_dataset(
    root: str | Path,
    *,
    corruption: str,
    severity: int,
    order: str = "sequential",
    seed: int = 0,
    num_examples: int | None = None,
    skip_examples: int = 0,
    normalize: str | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    resize_size: int | None = None,
    crop_size: int | None = None,
) -> OrderedSubset:
    """Build one ordered, optionally truncated ImageNet-C split.

        ``sequential`` keeps on-disk order (class-sorted for the folder layout, so a small
        ``num_examples`` covers only the first few classes); ``shuffle`` uses a permutation drawn from
        ``numpy.random.default_rng(seed)``. ``skip_examples`` drops the first S of that order and
    ``num_examples`` keeps the next N, so two splits with the same seed and non-overlapping ranges never
    share an image (the test and tuning subsets). Because the
        permutation depends only on the seed and the length, the same images are used for every corruption
        and for every model.
    """
    transform = build_transform(normalize, mean=mean, std=std, resize_size=resize_size, crop_size=crop_size)
    dataset = ImageNetC(root, corruption, severity, transform=transform)
    count = len(dataset)
    if order == "sequential":
        indices = np.arange(count, dtype=np.int64)
    elif order == "shuffle":
        indices = np.random.default_rng(seed).permutation(count).astype(np.int64)
    else:
        raise ValueError(f"order must be 'sequential' or 'shuffle', got {order!r}")
    if skip_examples < 0:
        raise ValueError("skip_examples must be non-negative")
    if skip_examples >= count:
        raise ValueError(f"skip_examples={skip_examples} leaves no images (the split has {count})")
    indices = indices[skip_examples:]
    if num_examples is not None:
        indices = indices[: min(num_examples, len(indices))]
    description = f"{corruption}/{severity};order={order};seed={seed}"
    if skip_examples:
        description += f";skip={skip_examples}"
    return OrderedSubset(dataset, indices, description=description)


def make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    """Loader that never reshuffles: order is fixed by the dataset's index array."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory(device),
    )


def _resolve_base(root: Path) -> Path:
    nested = root / "ImageNet-C"
    if nested.is_dir():
        return nested
    return root


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ImageNetC",
    "OrderedSubset",
    "build_dataset",
    "build_transform",
    "make_loader",
]
