"""Test-time BatchNorm normalization baseline."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm


class Norm(nn.Module):
    """Adapt BatchNorm statistics on target batches without gradient updates."""

    def __init__(
        self,
        model: nn.Module,
        eps: float = 1e-5,
        momentum: float = 0.1,
        *,
        prepare: Callable[[nn.Module], Any] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        self.model = configure_model(model, eps=eps, momentum=momentum)
        if prepare is not None:
            prepare(self.model)  # e.g. a BatchNorm statistics plan; runs before the reset snapshot
        self.model_state = deepcopy(self.model.state_dict())

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)

    def reset(self) -> None:
        self.model.load_state_dict(self.model_state, strict=True)


def configure_model(model: nn.Module, *, eps: float = 1e-5, momentum: float = 0.1) -> nn.Module:
    """Enable BatchNorm target-statistics behavior."""
    model.eval()
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            module.train(True)
            module.eps = float(eps)
            module.momentum = float(momentum)
    return model


def collect_stats(model: nn.Module) -> tuple[list[Tensor], list[str]]:
    """Collect BatchNorm running statistics for logging."""
    stats: list[Tensor] = []
    names: list[str] = []
    for module_name, module in model.named_modules():
        if not isinstance(module, _BatchNorm):
            continue
        state = module.state_dict()
        if module.affine:
            state.pop("weight", None)
            state.pop("bias", None)
        for name, tensor in state.items():
            stats.append(tensor)
            names.append(f"{module_name}.{name}" if module_name else name)
    return stats, names


__all__ = ["Norm", "collect_stats", "configure_model"]


def parameter_summary(model: nn.Module) -> dict[str, Any]:
    """Summarize BatchNorm layers used by the Norm baseline."""
    modules = [name for name, module in model.named_modules() if isinstance(module, _BatchNorm)]
    return {"batch_norm_modules": modules, "count": len(modules)}
