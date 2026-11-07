"""Tent: fully test-time adaptation by entropy minimization for Flax NNX."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.nnx import filterlib

from tnt_flax.config import NoAdaptableNormalizationError

NORM_TYPES = (nnx.BatchNorm, nnx.LayerNorm, nnx.GroupNorm, nnx.RMSNorm)


def norm_modules(
    model: nnx.Module, *, extra_types: tuple[type[nnx.Module], ...] = ()
) -> list[tuple[tuple[Any, ...], nnx.Module]]:
    """List supported normalization modules in graph order."""
    types = NORM_TYPES + extra_types
    return [(tuple(path), module) for path, module in nnx.iter_modules(model) if isinstance(module, types)]


def _affine_names(module: nnx.Module) -> tuple[str, ...]:
    if isinstance(module, (nnx.BatchNorm, nnx.LayerNorm, nnx.GroupNorm)):
        names: list[str] = []
        if getattr(module, "use_scale", True):
            names.append("scale")
        if getattr(module, "use_bias", True):
            names.append("bias")
        return tuple(names)
    if isinstance(module, nnx.RMSNorm):
        return ("scale",) if getattr(module, "use_scale", True) else ()
    return tuple(name for name, value in vars(module).items() if isinstance(value, nnx.Param))


def configure_model(model: nnx.Module, *, extra_types: tuple[type[nnx.Module], ...] = ()) -> nnx.Module:
    """Switch BatchNorm to batch statistics; only affine norm params are trainable."""
    modules = norm_modules(model, extra_types=extra_types)
    if not modules:
        raise NoAdaptableNormalizationError("Tent requires an affine normalization layer")
    for _, module in modules:
        if hasattr(module, "use_running_average"):
            module.use_running_average = False
    collect_params(model, extra_types=extra_types)
    return model


def collect_params(
    model: nnx.Module, *, extra_types: tuple[type[nnx.Module], ...] = ()
) -> tuple[filterlib.Filter, tuple[str, ...]]:
    """Return a filter selecting only affine normalization parameters."""
    modules = norm_modules(model, extra_types=extra_types)
    if not modules:
        raise NoAdaptableNormalizationError("Tent requires a normalization layer")
    allowed = {path: _affine_names(module) for path, module in modules}
    paths: list[tuple[Any, ...]] = []
    names: list[str] = []
    for path, _ in nnx.to_flat_state(nnx.state(model, nnx.Param)):
        path = tuple(path)
        for module_path, affine_names in allowed.items():
            if (
                len(path) == len(module_path) + 1
                and path[: len(module_path)] == module_path
                and path[-1] in affine_names
            ):
                paths.append(path)
                names.append(".".join(str(part) for part in path))
                break
    if not paths:
        raise NoAdaptableNormalizationError("normalization layers have no affine parameters")
    return nnx.All(nnx.Param, filterlib.PathIn(*paths)), tuple(names)


def check_model(model: nnx.Module, trainable_filter: filterlib.Filter) -> None:
    """Validate that the trainable filter is non-empty."""
    if not nnx.to_flat_state(nnx.state(model, trainable_filter)):
        raise NoAdaptableNormalizationError("Tent has no trainable normalization parameters")


def configure_batch_norm(model: nnx.Module, *, use_running_average: bool) -> nnx.Module:
    """Set BatchNorm running-statistics behavior."""
    for _, module in nnx.iter_modules(model):
        if isinstance(module, nnx.BatchNorm):
            module.use_running_average = use_running_average
    return model


def parameter_summary(model: nnx.Module, trainable_filter: filterlib.Filter | None = None) -> dict[str, Any]:
    """Summarize normalization layers and adaptable parameter count."""
    modules = norm_modules(model)
    if trainable_filter is None:
        trainable_filter, names = collect_params(model)
    else:
        names = tuple(
            ".".join(str(part) for part in path) for path, _ in nnx.to_flat_state(nnx.state(model, trainable_filter))
        )
    adaptable = sum(
        int(np.prod(np.shape(value[...]))) for _, value in nnx.to_flat_state(nnx.state(model, trainable_filter))
    )
    total = sum(int(np.prod(np.shape(value[...]))) for _, value in nnx.to_flat_state(nnx.state(model, nnx.Param)))
    return {
        "norm_modules": [".".join(str(part) for part in path) or "<root>" for path, _ in modules],
        "parameters": list(names),
        "adaptable_parameters": adaptable,
        "total_parameters": total,
        "fraction": (adaptable / total) if total else 0.0,
    }


def softmax_entropy(logits: jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    """Entropy of a softmax distribution from logits."""
    log_probs = jax.nn.log_softmax(logits, axis=axis)
    return -(jnp.exp(log_probs) * log_probs).sum(axis=axis)


def extract_logits(outputs: Any, logits_fn: Callable[[Any], jax.Array] | str | None = None) -> jax.Array:
    """Extract logits from an array, wrapper object, or dictionary."""
    if logits_fn is None:
        if not isinstance(outputs, jax.Array):
            raise TypeError("model returned a non-array output; pass logits_fn")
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
    if not isinstance(logits, jax.Array):
        raise TypeError("logits_fn did not return a jax.Array")
    return logits


class Tent:
    """Adapt normalization affine parameters by prediction entropy minimization."""

    def __init__(
        self,
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        steps: int = 1,
        episodic: bool = False,
        *,
        trainable_filter: filterlib.Filter | None = None,
        logits_fn: Callable[[Any], jax.Array] | str | None = None,
        forward_fn: Callable[[nnx.Module, jax.Array], Any] | None = None,
        entropy_axis: int = -1,
    ) -> None:
        if trainable_filter is None:
            trainable_filter, _ = collect_params(model)
        check_model(model, trainable_filter)
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.trainable_filter = trainable_filter
        self.logits_fn = logits_fn
        self.forward_fn = forward_fn
        self.entropy_axis = entropy_axis
        self.model_state = deepcopy(nnx.state(model))
        self.optimizer_state = deepcopy(nnx.state(optimizer))
        self._step = self._make_step()

    def _make_step(self):
        @nnx.jit
        def step(model: nnx.Module, optimizer: nnx.Optimizer, inputs: jax.Array):
            def loss_fn(current: nnx.Module):
                outputs = current(inputs) if self.forward_fn is None else self.forward_fn(current, inputs)
                logits = extract_logits(outputs, self.logits_fn)
                return softmax_entropy(logits, axis=self.entropy_axis).mean(), logits

            (loss, logits), grads = nnx.value_and_grad(
                loss_fn, has_aux=True, argnums=nnx.DiffState(0, self.trainable_filter)
            )(model)
            optimizer.update(model, grads)
            return logits, loss

        return step

    def __call__(self, inputs: jax.Array) -> jax.Array:
        if self.episodic:
            self.reset()
        logits = None
        for _ in range(self.steps):
            logits, _ = self._step(self.model, self.optimizer, inputs)
        assert logits is not None
        return logits

    def reset(self) -> None:
        nnx.update(self.model, deepcopy(self.model_state))
        nnx.update(self.optimizer, deepcopy(self.optimizer_state))


class Norm:
    """Test-time BatchNorm baseline."""

    def __init__(self, model: nnx.Module, *, eps: float = 1e-5, momentum: float = 0.99) -> None:
        self.model = model
        for _, module in nnx.iter_modules(model):
            if isinstance(module, nnx.BatchNorm):
                module.use_running_average = False
                module.epsilon = float(eps)
                module.momentum = float(momentum)
        self.model_state = deepcopy(nnx.state(model))

    def __call__(self, inputs: jax.Array) -> jax.Array:
        return self.model(inputs)

    def reset(self) -> None:
        nnx.update(self.model, deepcopy(self.model_state))


__all__ = [
    "NORM_TYPES",
    "NoAdaptableNormalizationError",
    "Norm",
    "Tent",
    "check_model",
    "collect_params",
    "configure_batch_norm",
    "configure_model",
    "extract_logits",
    "norm_modules",
    "parameter_summary",
    "softmax_entropy",
]
