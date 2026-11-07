"""Typed configuration sections for ImageNet-C weather experiments."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tnt_pytorch.models import ModelConfig

IMAGENET_C_WEATHER = ("snow", "frost", "fog", "brightness")
Order = Literal["sequential", "shuffle"]
AdaptationMethod = Literal["source", "norm", "tent"]
OptimizerName = Literal["adam", "sgd"]


@dataclass
class DataConfig:
    """ImageNet-C weather selection and deterministic ordering."""

    root: Path = Path("data")
    corruptions: tuple[str, ...] = IMAGENET_C_WEATHER
    severities: tuple[int, ...] = (5, 4, 3, 2, 1)
    num_examples: int | None = None
    order: Order = "sequential"
    batch_size: int = 64
    num_workers: int = 0
    normalize: str | None = None
    drop_last: bool = False

    def validate(self) -> None:
        if not self.corruptions:
            raise ValueError("at least one weather corruption is required")
        unknown = set(self.corruptions) - set(IMAGENET_C_WEATHER)
        if unknown:
            raise ValueError(f"only ImageNet-C weather corruptions are supported: {sorted(unknown)}")
        if not self.severities or any(severity not in (1, 2, 3, 4, 5) for severity in self.severities):
            raise ValueError("severities must be in [1, 5]")
        if self.num_examples is not None and self.num_examples < 1:
            raise ValueError("num_examples must be positive or None")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if self.order not in ("sequential", "shuffle"):
            raise ValueError("order must be sequential or shuffle")
        if self.normalize not in (None, "none", "imagenet"):
            raise ValueError("normalize must be none, imagenet, or None")


@dataclass
class AdaptConfig:
    """TENT and test-time normalization hyperparameters."""

    method: AdaptationMethod = "tent"
    steps: int = 1
    episodic: bool = False
    optimizer: OptimizerName = "sgd"
    lr: float = 2.5e-4
    beta1: float = 0.9
    beta2: float = 0.999
    momentum: float = 0.9
    weight_decay: float = 0.0
    epochs: int = 1
    bn_eps: float = 1e-5
    bn_momentum: float = 0.1
    gradient_checkpoint: bool = False

    def validate(self) -> None:
        if self.method not in ("source", "norm", "tent"):
            raise ValueError("method must be source, norm, or tent")
        if self.steps < 1 or self.epochs < 1:
            raise ValueError("steps and epochs must be positive")
        if self.lr <= 0 or self.weight_decay < 0:
            raise ValueError("lr must be positive and weight_decay non-negative")
        if self.optimizer not in ("adam", "sgd"):
            raise ValueError("optimizer must be adam or sgd")


@dataclass
class RuntimeConfig:
    """Device, reproducibility, and output settings."""

    device: str = "auto"
    seed: int = 0
    deterministic: bool = True
    amp: bool = False
    compile: bool = False
    max_batches: int | None = None
    output_dir: Path = Path("outputs")
    overwrite: bool = False

    def validate(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.max_batches is not None and self.max_batches < 1:
            raise ValueError("max_batches must be positive or None")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a non-empty string")


@dataclass
class Config:
    """Complete ImageNet-C weather run configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    adapt: AdaptConfig = field(default_factory=AdaptConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def validate(self) -> None:
        self.data.validate()
        self.adapt.validate()
        self.runtime.validate()

    def to_dict(self) -> dict[str, Any]:
        # Local import keeps the config package import graph acyclic.
        from tnt_pytorch.config.io import jsonable

        return jsonable(dataclasses.asdict(self))


def resolve_normalize(config: Config, spec: Any) -> str | None:
    """Resolve normalization precedence: data override, model override, model default."""
    if config.data.normalize is not None:
        return None if config.data.normalize == "none" else config.data.normalize
    if config.model.normalize is not None:
        return None if config.model.normalize == "none" else config.model.normalize
    return spec.normalize


__all__ = [
    "AdaptConfig",
    "AdaptationMethod",
    "Config",
    "DataConfig",
    "IMAGENET_C_WEATHER",
    "OptimizerName",
    "Order",
    "RuntimeConfig",
    "resolve_normalize",
]
