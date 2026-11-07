"""Model factories for torchvision, timm, custom, and tiny test models."""

from __future__ import annotations

import importlib
import os
from typing import Any

import torch
from torch import nn

from tnt_pytorch.models.checkpoints import load_checkpoint
from tnt_pytorch.models.config import ModelConfig, ModelSpec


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

    _ensure_ca_bundle()
    if config.source == "tiny":
        model = TinyCNN(num_classes=config.num_classes or 1000)
        spec = ModelSpec(
            "tiny",
            "tiny",
            config.normalize or "imagenet",
            config.num_classes or 1000,
            input_size=224,
        )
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
        spec = _timm_spec(model, config)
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


def _timm_spec(model: nn.Module, config: ModelConfig) -> ModelSpec:
    from timm.data import resolve_data_config

    data_config = resolve_data_config({}, model=model)
    mean = tuple(float(value) for value in data_config["mean"])
    std = tuple(float(value) for value in data_config["std"])
    input_size = int(config.input_size or data_config["input_size"][1])
    crop_pct = float(data_config.get("crop_pct", 0.875))
    return ModelSpec(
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


def _torchvision_model(config: ModelConfig) -> nn.Module:
    from torchvision import models

    weights = config.weights if config.pretrained else None
    if weights in ("none", ""):
        weights = None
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


__all__ = ["TinyCNN", "build_model"]
