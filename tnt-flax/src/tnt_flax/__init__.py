"""Tent for Flax NNX: fully test-time adaptation on ImageNet-C weather."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from tnt_flax.config import NoAdaptableNormalizationError
from tnt_flax.device import configure_runtime, device_info

if TYPE_CHECKING:
    from tnt_flax.models import ModelConfig, ModelSpec, ResNet, TinyCNN, build_model
    from tnt_flax.tent import Norm, Tent, collect_params, configure_model, extract_logits, softmax_entropy

try:
    __version__ = version("tnt-flax")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.0"

_LAZY = {
    "Tent": ("tnt_flax.tent", "Tent"),
    "Norm": ("tnt_flax.tent", "Norm"),
    "extract_logits": ("tnt_flax.tent", "extract_logits"),
    "softmax_entropy": ("tnt_flax.tent", "softmax_entropy"),
    "configure_model": ("tnt_flax.tent", "configure_model"),
    "collect_params": ("tnt_flax.tent", "collect_params"),
    "check_model": ("tnt_flax.tent", "check_model"),
    "parameter_summary": ("tnt_flax.tent", "parameter_summary"),
    "ModelConfig": ("tnt_flax.models", "ModelConfig"),
    "ModelSpec": ("tnt_flax.models", "ModelSpec"),
    "ResNet": ("tnt_flax.models", "ResNet"),
    "TinyCNN": ("tnt_flax.models", "TinyCNN"),
    "build_model": ("tnt_flax.models", "build_model"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        module_name, attribute = _LAZY[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ModelConfig",
    "ModelSpec",
    "NoAdaptableNormalizationError",
    "Norm",
    "ResNet",
    "Tent",
    "TinyCNN",
    "build_model",
    "check_model",
    "collect_params",
    "configure_model",
    "configure_runtime",
    "device_info",
    "extract_logits",
    "parameter_summary",
    "softmax_entropy",
    "__version__",
]
