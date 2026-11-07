"""Deterministic ImageNet-C weather data.

The implementation is split by responsibility:

``indexing``
    Subset selection and manifest hashing.
``transforms``
    Image decoding, resize/crop, and normalization.
``dataset``
    JPEG and packed-npy readers.
``loader``
    Deterministic DataLoader construction.
``download``
    Resumable weather archive download.
"""

from tnt_pytorch.config import IMAGENET_C_WEATHER
from tnt_pytorch.data.dataset import ImageNetC, build_dataset
from tnt_pytorch.data.indexing import make_indices, manifest_hash
from tnt_pytorch.data.layouts import Layout, resolve_layout
from tnt_pytorch.data.loader import make_loader
from tnt_pytorch.data.transforms import ImageTransform, build_transform

__all__ = [
    "IMAGENET_C_WEATHER",
    "ImageNetC",
    "ImageTransform",
    "Layout",
    "build_dataset",
    "build_transform",
    "make_indices",
    "make_loader",
    "manifest_hash",
    "resolve_layout",
]
