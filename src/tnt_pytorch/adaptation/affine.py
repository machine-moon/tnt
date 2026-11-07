"""Normalization layers, affine parameters, and TENT model configuration."""

from __future__ import annotations

from typing import Any

from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm


class NoAdaptableNormalizationError(RuntimeError):
    """Raised when a model has no normalization layer with affine parameters."""


def _rms_norm_type() -> type[nn.Module] | None:
    candidate = getattr(nn, "RMSNorm", None)
    return candidate if isinstance(candidate, type) else None


def _norm_types() -> tuple[type[nn.Module], ...]:
    types: list[type[nn.Module]] = [
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    ]
    rms = _rms_norm_type()
    if rms is not None:
        types.append(rms)
    return tuple(types)


NORM_TYPES = _norm_types()


def _is_norm(module: nn.Module, extra_types: tuple[type[nn.Module], ...] = ()) -> bool:
    return isinstance(module, NORM_TYPES + extra_types)


def _affine_enabled(module: nn.Module) -> bool:
    if isinstance(module, (_BatchNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
        return bool(getattr(module, "affine", False))
    if isinstance(module, nn.GroupNorm):
        return bool(getattr(module, "affine", False))
    if isinstance(module, nn.LayerNorm):
        return bool(getattr(module, "elementwise_affine", False))
    rms = _rms_norm_type()
    if rms is not None and isinstance(module, rms):
        return bool(getattr(module, "elementwise_affine", False))
    return True


def _affine_parameters(module: nn.Module) -> list[tuple[str, nn.Parameter]]:
    if not _affine_enabled(module):
        return []
    found: list[tuple[str, nn.Parameter]] = []
    for name in ("weight", "bias", "scale"):
        parameter = getattr(module, name, None)
        if isinstance(parameter, nn.Parameter):
            found.append((name, parameter))
    return found


def _norm_modules(model: nn.Module, extra_types: tuple[type[nn.Module], ...] = ()) -> list[tuple[str, nn.Module]]:
    return [(name, module) for name, module in model.named_modules() if _is_norm(module, extra_types)]


def configure_model(model: nn.Module, *, extra_types: tuple[type[nn.Module], ...] = ()) -> nn.Module:
    """Freeze the model and enable gradient adaptation of normalization affine parameters.

    BatchNorm layers use target batch statistics and source running statistics are
    discarded. Other normalization layers expose only their affine parameters.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    modules = _norm_modules(model, extra_types)
    if not modules:
        raise NoAdaptableNormalizationError("Tent requires at least one affine normalization layer")

    model.eval()
    model.requires_grad_(False)
    trainable = 0
    for _, module in modules:
        if isinstance(module, _BatchNorm):
            module.train(True)
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
            module.num_batches_tracked = None
        else:
            module.train(False)
        for _, parameter in _affine_parameters(module):
            parameter.requires_grad_(True)
            trainable += 1
    if trainable == 0:
        raise NoAdaptableNormalizationError("normalization layers have no affine parameters")
    return model


def collect_params(
    model: nn.Module, *, extra_types: tuple[type[nn.Module], ...] = ()
) -> tuple[list[nn.Parameter], list[str]]:
    """Collect affine normalization parameters in deterministic module order."""
    params: list[nn.Parameter] = []
    names: list[str] = []
    seen: set[int] = set()
    for module_name, module in _norm_modules(model, extra_types):
        for parameter_name, parameter in _affine_parameters(module):
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            params.append(parameter)
            names.append(f"{module_name}.{parameter_name}" if module_name else parameter_name)
    return params, names


def check_model(model: nn.Module, *, extra_types: tuple[type[nn.Module], ...] = ()) -> None:
    """Validate that a configured model has trainable norm parameters only."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not _norm_modules(model, extra_types):
        raise NoAdaptableNormalizationError("Tent needs a normalization layer")
    trainable = [parameter.requires_grad for parameter in model.parameters()]
    if not any(trainable):
        raise NoAdaptableNormalizationError("Tent needs trainable normalization parameters")
    if all(trainable):
        raise AssertionError("Tent should not update all parameters; call configure_model() first")


def parameter_summary(model: nn.Module, *, extra_types: tuple[type[nn.Module], ...] = ()) -> dict[str, Any]:
    """Summarize normalization layers and adaptable parameters."""
    modules = _norm_modules(model, extra_types)
    params, names = collect_params(model, extra_types=extra_types)
    total = sum(parameter.numel() for parameter in model.parameters())
    adaptable = sum(parameter.numel() for parameter in params)
    return {
        "norm_modules": [name for name, _ in modules],
        "parameters": names,
        "adaptable_parameters": adaptable,
        "total_parameters": total,
        "fraction": (adaptable / total) if total else 0.0,
    }


__all__ = [
    "NORM_TYPES",
    "NoAdaptableNormalizationError",
    "check_model",
    "collect_params",
    "configure_model",
    "parameter_summary",
]
