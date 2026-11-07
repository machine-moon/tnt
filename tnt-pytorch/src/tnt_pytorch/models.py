"""Model construction and tiny test models."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

ModelSource = Literal["torchvision", "timm", "custom", "tiny"]


@dataclass(frozen=True)
class ModelConfig:
    """How to construct the classifier passed to Tent."""

    source: ModelSource = "torchvision"
    name: str = "resnet50"
    pretrained: bool = True
    num_classes: int | None = 1000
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
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    resize_size: int | None = None
    crop_size: int | None = None


class TinyCNN(nn.Module):
    """Small BatchNorm CNN for CPU tests."""

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))


def build_model(config: ModelConfig) -> tuple[nn.Module, ModelSpec]:
    """Build a model and its resolved preprocessing metadata."""
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be a ModelConfig")
    if config.source == "tiny":
        model = TinyCNN(num_classes=config.num_classes or 1000)
        spec = ModelSpec("tiny", "tiny", config.normalize or "imagenet", config.num_classes or 1000, input_size=224)
    elif config.source == "torchvision":
        model = _torchvision_model(config)
        spec = ModelSpec(
            config.name,
            "torchvision",
            config.normalize or "imagenet",
            config.num_classes or 1000,
            logits_fn=config.logits,
            input_size=224,
        )
    elif config.source == "timm":
        model = _timm_model(config)
        data_config = _timm_data_config(model)
        mean = tuple(float(value) for value in data_config["mean"])
        std = tuple(float(value) for value in data_config["std"])
        input_size = int(data_config["input_size"][1])
        crop_pct = float(data_config.get("crop_pct", 0.875))
        spec = ModelSpec(
            config.name,
            "timm",
            config.normalize or ("imagenet" if _is_imagenet_stats(mean, std) else None),
            config.num_classes or 1000,
            logits_fn=config.logits,
            input_size=input_size,
            mean=mean,
            std=std,
            resize_size=max(1, round(input_size / crop_pct)),
            crop_size=input_size,
        )
    elif config.source == "custom":
        model = _custom_model(config)
        spec = ModelSpec(
            config.name,
            "custom",
            config.normalize or "none",
            config.num_classes,
            logits_fn=config.logits,
        )
    else:
        raise ValueError(f"unknown model source {config.source!r}")
    if config.checkpoint is not None:
        load_checkpoint(model, config.checkpoint)
    return model, spec


def _torchvision_model(config: ModelConfig) -> nn.Module:
    from torchvision import models

    weights = "DEFAULT" if config.pretrained else None
    kwargs: dict[str, Any] = {"weights": weights}
    if config.num_classes is not None:
        kwargs["num_classes"] = config.num_classes
    try:
        return models.get_model(config.name, **kwargs)
    except (TypeError, ValueError) as error:
        raise ValueError(f"could not build torchvision model {config.name!r}: {error}") from error


def _timm_model(config: ModelConfig) -> nn.Module:
    _ensure_ca_bundle()
    import timm

    kwargs: dict[str, Any] = {"pretrained": config.pretrained}
    if config.num_classes is not None:
        kwargs["num_classes"] = config.num_classes
    try:
        return timm.create_model(config.name, **kwargs)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"could not build timm model {config.name!r}: {error}") from error


def _timm_data_config(model: nn.Module) -> dict[str, Any]:
    from timm.data import resolve_data_config

    return resolve_data_config({}, model=model)


def _ensure_ca_bundle() -> None:
    """Prefer certifi's CA bundle for Hugging Face/timm downloads when available."""
    try:
        import certifi
    except ImportError:  # pragma: no cover
        return
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())


def _is_imagenet_stats(mean: tuple[float, ...], std: tuple[float, ...]) -> bool:
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    return all(abs(a - b) < 1e-3 for a, b in zip(mean, imagenet_mean)) and all(
        abs(a - b) < 1e-3 for a, b in zip(std, imagenet_std)
    )


def _custom_model(config: ModelConfig) -> nn.Module:
    if not config.factory:
        raise ValueError("source='custom' requires model.factory='module:callable'")
    module_name, separator, attribute = config.factory.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("model.factory must have the form 'module:callable'")
    model = getattr(importlib.import_module(module_name), attribute)()
    if not isinstance(model, nn.Module):
        raise TypeError("custom factory must return a torch.nn.Module")
    return model


def load_checkpoint(model: nn.Module, path: str | Path) -> nn.Module:
    """Load a plain state-dict checkpoint."""
    payload: Any = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint {path} does not contain a state dict")
    model.load_state_dict(payload, strict=True)
    return model


__all__ = ["ModelConfig", "ModelSource", "ModelSpec", "TinyCNN", "build_model", "load_checkpoint"]
