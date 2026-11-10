"""Tent: fully test-time adaptation by entropy minimization."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn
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
    if isinstance(module, (nn.LayerNorm,)):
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


def softmax_entropy(logits: Tensor, dim: int = 1) -> Tensor:
    """Entropy of a softmax distribution from logits."""
    log_probs = torch.log_softmax(logits, dim=dim)
    return -(log_probs.exp() * log_probs).sum(dim=dim)


def extract_logits(outputs: Any, logits_fn: Callable[[Any], Tensor] | str | None = None) -> Tensor:
    """Extract logits from a tensor, wrapper object, or dictionary."""
    if logits_fn is None:
        if not isinstance(outputs, Tensor):
            raise TypeError("model returned a non-tensor output; pass logits_fn")
        return outputs
    if callable(logits_fn):
        logits = logits_fn(outputs)
    elif isinstance(logits_fn, str):
        value = outputs
        for part in logits_fn.split("."):
            value = value[part] if isinstance(value, dict) else getattr(value, part)
        logits = value
    else:
        raise TypeError("logits_fn must be callable, a dotted path, or None")
    if not isinstance(logits, Tensor):
        raise TypeError("logits_fn did not return a torch.Tensor")
    return logits


class Tent(nn.Module):
    """Adapt normalization affine parameters by prediction entropy minimization."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        steps: int = 1,
        episodic: bool = False,
        *,
        logits_fn: Callable[[Any], Tensor] | str | None = None,
        forward_fn: Callable[[nn.Module, Tensor], Any] | None = None,
        reduce: Callable[[Tensor], Tensor | None] | None = None,
        objective: Callable[[Tensor], Tensor | None] | None = None,
        on_phase: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a torch.optim.Optimizer")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.logits_fn = logits_fn
        self.forward_fn = forward_fn
        if objective is not None and reduce is not None:
            raise ValueError("pass either reduce (entropy -> loss) or objective (logits -> loss), not both")
        self.reduce = reduce
        self.objective = objective
        self.on_phase = on_phase
        self.model_state, self.optimizer_state = copy_model_and_optimizer(model, optimizer)

    def forward(self, x: Tensor) -> Any:
        if self.episodic:
            self.reset()
        outputs: Any = None
        for _ in range(self.steps):
            outputs = forward_and_adapt(
                x,
                self.model,
                self.optimizer,
                logits_fn=self.logits_fn,
                forward_fn=self.forward_fn,
                reduce=self.reduce,
                objective=self.objective,
                on_phase=self.on_phase,
            )
        return outputs

    def reset(self) -> None:
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)


@torch.enable_grad()
def forward_and_adapt(
    x: Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    logits_fn: Callable[[Any], Tensor] | str | None = None,
    forward_fn: Callable[[nn.Module, Tensor], Any] | None = None,
    reduce: Callable[[Tensor], Tensor | None] | None = None,
    objective: Callable[[Tensor], Tensor | None] | None = None,
    on_phase: Callable[[str], None] | None = None,
) -> Any:
    """Forward, minimize the adaptation loss (batch entropy by default), update, return the pre-update output.

    ``reduce`` turns the per-sample entropies into the scalar loss (default: the batch mean).
    ``objective`` replaces the whole loss: it maps the logits to a scalar (for example the COME loss).
    Either may return ``None`` to skip the backward pass and the optimizer step for this batch.
    ``on_phase(name)`` is called at "begin" and after "forward", "loss", "backward" and "step" (a
    skipped batch reports neither "backward" nor "step"); ``measure.PhaseTimer`` uses it for timing.
    """
    if on_phase is not None:
        on_phase("begin")
    outputs = model(x) if forward_fn is None else forward_fn(model, x)
    logits = extract_logits(outputs, logits_fn)
    if on_phase is not None:
        on_phase("forward")
    if objective is not None:
        loss = objective(logits)
    else:
        entropy = softmax_entropy(logits, dim=1)
        loss = entropy.mean() if reduce is None else reduce(entropy)
    if on_phase is not None:
        on_phase("loss")
    if loss is not None:
        loss.backward()
        if on_phase is not None:
            on_phase("backward")
        optimizer.step()
        if on_phase is not None:
            on_phase("step")
    optimizer.zero_grad(set_to_none=True)
    return outputs


def copy_model_and_optimizer(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy model and optimizer state for episodic resets."""
    return deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())


def load_model_and_optimizer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
) -> None:
    """Restore model and optimizer state."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


__all__ = [
    "NORM_TYPES",
    "NoAdaptableNormalizationError",
    "Tent",
    "check_model",
    "collect_params",
    "configure_model",
    "copy_model_and_optimizer",
    "extract_logits",
    "forward_and_adapt",
    "load_model_and_optimizer",
    "parameter_summary",
    "softmax_entropy",
]
