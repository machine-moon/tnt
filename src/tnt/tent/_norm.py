"""Normalization-layer discovery and TENT model configuration."""

from dataclasses import dataclass

from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.modules.instancenorm import _InstanceNorm

from tnt._validate import check_type

NORM_TYPES: tuple[type[nn.Module], ...] = (_BatchNorm, _InstanceNorm, nn.LayerNorm, nn.GroupNorm, nn.RMSNorm)


class NoNormalizationError(ValueError):
    """Raised when a model has no affine normalization parameters to adapt."""


@dataclass(frozen=True, slots=True)
class ParameterShare:
    """How much of a model TENT adapts.

    Attributes:
        adapted: Adapted scalar parameters.
        total: Scalar parameters in the model.
        tensors: Names of the adapted tensors, in module order.
    """

    adapted: int
    total: int
    tensors: tuple[str, ...]

    @property
    def fraction(self) -> float:
        """Adapted share of the model, in [0, 1]."""
        return self.adapted / self.total if self.total else 0.0


def adapted_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """List the affine parameters of every normalization layer, each shared parameter once.

    Args:
        model: Any PyTorch model.

    Returns:
        (qualified name, parameter) pairs in module order.

    Raises:
        TypeError: If model is not a module.
    """
    check_type(model, nn.Module, "model")
    found: dict[int, tuple[str, nn.Parameter]] = {}
    for module_name, module in model.named_modules():
        if _has_affine(module):
            for name, parameter in module.named_parameters(recurse=False):
                found.setdefault(id(parameter), (f"{module_name}.{name}".lstrip("."), parameter))
    return list(found.values())


def configure(model: nn.Module) -> nn.Module:
    """Prepare a model for TENT in place.

    Only normalization affine parameters stay trainable. BatchNorm layers use target-batch statistics;
    every other layer stays in evaluation mode.

    Args:
        model: The source model.

    Returns:
        The same model.

    Raises:
        TypeError: If model is not a module.
        NoNormalizationError: If the model has nothing to adapt.
    """
    parameters = adapted_parameters(model)
    if not parameters:
        raise NoNormalizationError(f"{type(model).__name__} has no affine normalization parameters")
    model.eval().requires_grad_(False)
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            module.train()
            module.track_running_stats = False
            module.running_mean = module.running_var = module.num_batches_tracked = None
    for _, parameter in parameters:
        parameter.requires_grad_(True)
    return model


def parameter_share(model: nn.Module) -> ParameterShare:
    """Count the parameters TENT adapts against the whole model.

    Args:
        model: Any PyTorch model.

    Returns:
        The adapted and total counts.

    Raises:
        TypeError: If model is not a module.
    """
    parameters = adapted_parameters(model)
    return ParameterShare(
        adapted=sum(parameter.numel() for _, parameter in parameters),
        total=sum(parameter.numel() for parameter in model.parameters()),
        tensors=tuple(name for name, _ in parameters),
    )


def _has_affine(module: nn.Module) -> bool:
    return isinstance(module, NORM_TYPES) and bool(
        getattr(module, "affine", False) or getattr(module, "elementwise_affine", False)
    )
