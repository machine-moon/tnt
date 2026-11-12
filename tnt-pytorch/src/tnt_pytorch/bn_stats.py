"""Where BatchNorm gets its normalization statistics during test-time adaptation.

TENT and the ``norm`` baseline normalize every BatchNorm layer with the statistics of the *current
batch*. That breaks down on small batches, and fails outright for BatchNorm layers that see one value
per image (BatchNorm after global pooling, e.g. LeViT's two classifier heads): at batch 1 PyTorch
raises "Expected more than 1 value per channel when training", and at batch 2 every feature becomes
exactly +1 or -1.

This module changes only where the statistics come from; it never touches the loss:

* ``batch``  — current-batch statistics (the TENT / ``norm`` default).
* ``source`` — the statistics stored from training (normal inference behaviour).
* ``blend``  — Modification 1: ``alpha * training + (1 - alpha) * batch`` for the mean and the variance
  (Schneider et al., NeurIPS 2020). The batch part stays in the autograd graph, exactly as in a
  train-mode BatchNorm, so TENT's gradient is unchanged in form. ``alpha = 0`` is plain ``batch`` and
  ``alpha = 1`` is ``source``; both use the native layers, so ``alpha = 0`` reproduces TENT exactly.

Two per-layer overrides apply whatever the mode:

* ``freeze_pooled=True`` (the head fix): BatchNorm layers that see one value per image keep their
  training statistics. Those layers are found by a dry forward pass, so no layer names are
  hard-coded. ``setup_adaptation`` also stops training their scale and shift.
* ``source_prefixes`` (the optional stage-swap test): BatchNorm layers under these module-name
  prefixes keep their training statistics, e.g. one stage at a time.

Use it in two steps, because the training statistics must be captured before ``configure_model``
discards them::

    plan = plan_batchnorm(model, mode="blend", alpha=0.9)   # on the pretrained model
    ...configure the model for norm / tent...
    apply_batchnorm_plan(model, plan)                       # before the wrapper copies state
"""

from __future__ import annotations

import types
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm

BN_STATS_MODES = ("batch", "source", "blend")


@dataclass
class BatchNormPlan:
    """What ``apply_batchnorm_plan`` will do, plus the training statistics it needs."""

    mode: str = "batch"
    alpha: float = 0.0
    freeze_pooled: bool = True
    pooled: list[str] = field(default_factory=list)
    source_prefixes: tuple[str, ...] = ()
    source: dict[str, tuple[Tensor, Tensor]] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "bn_stats": self.mode,
            "bn_blend_alpha": self.alpha if self.mode == "blend" else None,
            "freeze_pooled_bn": self.freeze_pooled,
            "pooled_bn_layers": list(self.pooled),
            "bn_source_prefixes": list(self.source_prefixes),
            "batchnorm_layers": len(self.source),
        }


def batchnorm_layers(model: nn.Module) -> list[tuple[str, _BatchNorm]]:
    return [(name, module) for name, module in model.named_modules() if isinstance(module, _BatchNorm)]


def under_prefix(name: str, prefixes: Sequence[str]) -> bool:
    """``blocks.1`` matches ``blocks.1`` and ``blocks.1.bn`` but not ``blocks.10``."""
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


@torch.no_grad()
def find_pooled_batchnorms(model: nn.Module, input_shape: Sequence[int] = (3, 224, 224)) -> list[str]:
    """Names of BatchNorm layers that see exactly one value per channel per image.

    Runs one dry forward pass of two zero images in eval mode (the model's mode is restored). Layers on
    token sequences flattened into the batch dimension (e.g. LeViT's ``[batch * tokens, channels]``) are
    *not* pooled: they see many values per image.
    """
    layers = batchnorm_layers(model)
    if not layers:
        return []
    batch = 2
    found: list[str] = []
    hooks = []
    for name, module in layers:

        def hook(_module: nn.Module, inputs: tuple[Any, ...], name: str = name) -> None:
            x = inputs[0]
            if isinstance(x, Tensor) and x.dim() >= 2 and x.numel() // (x.shape[1] * batch) == 1:
                found.append(name)

        hooks.append(module.register_forward_pre_hook(hook))
    was_training = {module: module.training for module in model.modules()}
    try:
        model.eval()
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
        model(torch.zeros(batch, *input_shape, device=device, dtype=dtype))
    finally:
        for handle in hooks:
            handle.remove()
        for module, training in was_training.items():
            module.train(training)
    return sorted(set(found), key=found.index)


def plan_batchnorm(
    model: nn.Module,
    mode: str = "batch",
    *,
    alpha: float = 0.0,
    freeze_pooled: bool = True,
    source_prefixes: Sequence[str] = (),
    input_shape: Sequence[int] = (3, 224, 224),
) -> BatchNormPlan:
    """Capture training statistics and find pooled layers. Call on the *pretrained* model."""
    if mode not in BN_STATS_MODES:
        raise ValueError(f"bn_stats must be one of {BN_STATS_MODES}, got {mode!r}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("bn_blend_alpha must be in [0, 1]")
    source: dict[str, tuple[Tensor, Tensor]] = {}
    for name, module in batchnorm_layers(model):
        mean, var = module.running_mean, module.running_var
        if isinstance(mean, Tensor) and isinstance(var, Tensor):
            source[name] = (mean.detach().clone(), var.detach().clone())
    prefixes = tuple(source_prefixes)
    unmatched = [prefix for prefix in prefixes if not any(under_prefix(name, (prefix,)) for name in source)]
    if unmatched:
        raise ValueError(f"bn_source_prefixes matched no BatchNorm layer: {unmatched}")
    pooled = find_pooled_batchnorms(model, input_shape) if freeze_pooled else []
    return BatchNormPlan(
        mode=mode, alpha=alpha, freeze_pooled=freeze_pooled, pooled=pooled, source_prefixes=prefixes, source=source
    )


def _use_fixed_statistics(module: _BatchNorm, mean: Tensor, var: Tensor) -> None:
    """Eval-mode BatchNorm that normalizes with ``mean``/``var`` (registered as buffers)."""
    module.running_mean = mean.clone()
    module.running_var = var.clone()
    module.track_running_stats = True
    module.train(False)


def _blended_forward(self: Any, x: Tensor) -> Tensor:
    """BatchNorm with ``alpha * training + (1 - alpha) * batch`` statistics.

    Written out by hand (instead of ``F.batch_norm``) so the gradient flows through the batch mean
    and variance, as in a train-mode layer. Also handles timm's ``BatchNormAct2d``, which applies
    ``drop`` and ``act`` after normalizing.
    """
    alpha = float(self.blend_alpha)
    dims = [0, *range(2, x.dim())]
    shape = [1, x.shape[1], *([1] * (x.dim() - 2))]
    batch_mean = x.mean(dim=dims)
    batch_var = x.var(dim=dims, unbiased=False)
    mean = alpha * self.blend_source_mean.to(x.dtype) + (1.0 - alpha) * batch_mean
    var = alpha * self.blend_source_var.to(x.dtype) + (1.0 - alpha) * batch_var
    out = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + self.eps)
    if self.affine:
        out = out * self.weight.view(shape) + self.bias.view(shape)
    drop, act = getattr(self, "drop", None), getattr(self, "act", None)
    if isinstance(drop, nn.Module):
        out = drop(out)
    if isinstance(act, nn.Module):
        out = act(out)
    return out


def _use_blended_statistics(module: _BatchNorm, mean: Tensor, var: Tensor, alpha: float) -> None:
    module.register_buffer("blend_source_mean", mean.clone())
    module.register_buffer("blend_source_var", var.clone())
    module.register_buffer("blend_alpha", torch.tensor(float(alpha)))
    module.forward = types.MethodType(_blended_forward, module)


def apply_batchnorm_plan(model: nn.Module, plan: BatchNormPlan) -> dict[str, Any]:
    """Apply ``plan`` to a model already configured for ``norm`` or ``tent``.

    Call it before the adaptation wrapper snapshots the model state, so episodic resets restore the
    training statistics too. Returns a summary for the run manifest.
    """
    by_name = dict(batchnorm_layers(model))
    missing = [name for name in plan.pooled if name not in by_name]
    if missing:
        raise ValueError(f"BatchNorm plan names layers the model does not have: {missing}")
    fixed, blended = [], []
    for name, module in by_name.items():
        stats = plan.source.get(name)
        keep_source = (
            name in plan.pooled
            or under_prefix(name, plan.source_prefixes)
            or plan.mode == "source"
            or (plan.mode == "blend" and plan.alpha >= 1.0)
        )
        if keep_source:
            if stats is None:
                raise ValueError(f"no training statistics for BatchNorm layer {name!r}")
            _use_fixed_statistics(module, *stats)
            fixed.append(name)
        elif plan.mode == "blend" and plan.alpha > 0.0:
            if stats is None:
                raise ValueError(f"no training statistics for BatchNorm layer {name!r}")
            _use_blended_statistics(module, *stats, plan.alpha)
            blended.append(name)
    return {**plan.summary(), "fixed_statistics_layers": len(fixed), "blended_layers": len(blended)}


__all__ = [
    "BN_STATS_MODES",
    "BatchNormPlan",
    "apply_batchnorm_plan",
    "batchnorm_layers",
    "find_pooled_batchnorms",
    "plan_batchnorm",
    "under_prefix",
]
