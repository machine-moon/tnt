"""Model configuration types."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ModelSource = Literal["torchvision", "timm", "custom", "tiny"]


@dataclass(frozen=True)
class ModelConfig:
    """How to construct the classifier passed to TENT."""

    source: ModelSource = "torchvision"
    name: str = "resnet50"
    pretrained: bool = True
    weights: str | None = "DEFAULT"
    num_classes: int | None = 1000
    factory: str | None = None
    checkpoint: Path | None = None
    logits: str | None = None
    normalize: str | None = None
    input_size: int | None = None


@dataclass(frozen=True)
class ModelSpec:
    """Resolved model metadata and preprocessing recipe."""

    name: str
    source: str
    normalize: str | None
    num_classes: int | None
    logits_fn: str | None = None
    input_size: int | None = None
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    resize_size: int | None = None
    crop_size: int | None = None


__all__ = ["ModelConfig", "ModelSource", "ModelSpec"]
