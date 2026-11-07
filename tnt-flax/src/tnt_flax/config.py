"""Typed configuration for ImageNet-C weather experiments (no JAX imports)."""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast, get_args, get_origin, get_type_hints

import yaml

IMAGENET_C_WEATHER = ("snow", "frost", "fog", "brightness")
Order = Literal["sequential", "shuffle"]
AdaptationMethod = Literal["source", "norm", "tent"]
OptimizerName = Literal["adam", "sgd"]
ModelSource = Literal["resnet", "tiny", "custom"]


class NoAdaptableNormalizationError(RuntimeError):
    """Raised when an NNX model has no affine normalization parameters."""


@dataclass
class ModelConfig:
    """How to construct the NNX classifier passed to Tent."""

    source: ModelSource = "resnet"
    name: str = "resnet18"
    num_classes: int = 1000
    factory: str | None = None
    checkpoint: Path | None = None
    logits: str | None = None
    normalize: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    """Resolved model metadata."""

    name: str
    source: str
    normalize: str | None
    num_classes: int | None
    logits_fn: str | None = None
    input_size: int | None = None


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
        if set(self.corruptions) - set(IMAGENET_C_WEATHER):
            raise ValueError("only ImageNet-C weather corruptions are supported")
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
    """Tent and test-time normalization hyperparameters."""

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
    bn_momentum: float = 0.99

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
        return jsonable(dataclasses.asdict(self))


def load_yaml(path: str | Path) -> Config:
    """Load a plain YAML configuration into typed dataclasses."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return _from_dict(Config, data)


def dump_yaml(config: Config) -> str:
    """Serialize a configuration as plain YAML."""
    return yaml.safe_dump(config.to_dict(), sort_keys=False)


def _from_dict(cls: type, data: Any) -> Any:
    if not isinstance(data, dict):
        raise TypeError(f"expected a mapping for {cls.__name__}")
    fields = {item.name: item for item in dataclasses.fields(cast(Any, cls))}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    hints = get_type_hints(cls)
    return cls(**{name: _coerce(hints[name], value) for name, value in data.items()})


def _coerce(tp: Any, value: Any) -> Any:
    origin = get_origin(tp)
    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, value)
    if tp is Path:
        return Path(value)
    if origin is tuple:
        return tuple(value)
    if origin in (types.UnionType, typing.Union):
        if value is None:
            return None
        for candidate in get_args(tp):
            if candidate is not type(None):
                return _coerce(candidate, value)
    return value


def resolve_normalize(config: Config, spec: ModelSpec) -> str | None:
    """Resolve data normalization precedence: data override, model override, model default."""
    if config.data.normalize is not None:
        return None if config.data.normalize == "none" else config.data.normalize
    if config.model.normalize is not None:
        return None if config.model.normalize == "none" else config.model.normalize
    return spec.normalize


def jsonable(value: Any) -> Any:
    """Convert nested dataclasses, paths, and tuples into JSON-friendly values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    return value


__all__ = [
    "AdaptConfig",
    "AdaptationMethod",
    "Config",
    "DataConfig",
    "IMAGENET_C_WEATHER",
    "ModelConfig",
    "ModelSource",
    "ModelSpec",
    "NoAdaptableNormalizationError",
    "OptimizerName",
    "RuntimeConfig",
    "dump_yaml",
    "jsonable",
    "load_yaml",
    "resolve_normalize",
]
