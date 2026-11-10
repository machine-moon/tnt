"""Where BatchNorm gets its normalization statistics during test-time adaptation.

TENT and the ``norm`` baseline normalize every BatchNorm layer with the statistics of the *current
batch*. That breaks down on small batches, and fails outright for BatchNorm layers that see one value
per image (BatchNorm after global pooling, e.g. LeViT's two classifier heads): at batch 1 PyTorch
raises "Expected more than 1 value per channel when training", and at batch 2 every feature becomes
exactly +1 or -1.

This module changes only where the statistics come from; it never touches the loss or which
parameters are trained:

* ``batch``  — current-batch statistics (the TENT / ``norm`` default).
* ``source`` — the statistics stored from training (normal inference behaviour).
* ``ema``    — a running average over the test stream that starts from the training statistics:
  ``mean <- (1 - m) * mean + m * batch_mean`` (same for the variance), updated before each batch is
  normalized. The averaged statistics are constants for the gradient.

Independently, ``freeze_pooled=True`` keeps BatchNorm layers that see one value per image on their
training statistics whatever the mode (the M1 fix). Those layers are found by a dry forward pass, so no
layer names are hard-coded.

Use it in two steps, because the training statistics must be captured before ``configure_model``
discards them::

    plan = plan_batchnorm(model, mode="ema", freeze_pooled=True)   # on the pretrained model
    ...configure the model for norm / tent...
    apply_batchnorm_plan(model, plan)                              # before the wrapper copies state

Every BatchNorm subclass that follows ``torch.nn.BatchNorm``'s eval-mode semantics works (including
timm's ``BatchNormAct2d``): a layer put in eval mode with ``running_mean``/``running_var`` set
normalizes with those tensors, so the layer's own ``forward`` is reused unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm

BN_STATS_MODES = ("batch", "source", "ema")


@dataclass
class BatchNormPlan:
    """What ``apply_batchnorm_plan`` will do, plus the training statistics it needs."""

    mode: str = "batch"
    momentum: float = 0.1
    freeze_pooled: bool = True
    pooled: list[str] = field(default_factory=list)
    source: dict[str, tuple[Tensor, Tensor]] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "bn_stats": self.mode,
            "bn_ema_momentum": self.momentum if self.mode == "ema" else None,
            "freeze_pooled_bn": self.freeze_pooled,
            "pooled_bn_layers": list(self.pooled),
            "batchnorm_layers": len(self.source),
        }


def batchnorm_layers(model: nn.Module) -> list[tuple[str, _BatchNorm]]:
    return [(name, module) for name, module in model.named_modules() if isinstance(module, _BatchNorm)]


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
    momentum: float = 0.1,
    freeze_pooled: bool = True,
    input_shape: Sequence[int] = (3, 224, 224),
) -> BatchNormPlan:
    """Capture training statistics and find pooled layers. Call on the *pretrained* model."""
    if mode not in BN_STATS_MODES:
        raise ValueError(f"bn_stats must be one of {BN_STATS_MODES}, got {mode!r}")
    if not 0.0 < momentum <= 1.0:
        raise ValueError("bn_ema_momentum must be in (0, 1]")
    source: dict[str, tuple[Tensor, Tensor]] = {}
    for name, module in batchnorm_layers(model):
        mean, var = module.running_mean, module.running_var
        if isinstance(mean, Tensor) and isinstance(var, Tensor):
            source[name] = (mean.detach().clone(), var.detach().clone())
    pooled = find_pooled_batchnorms(model, input_shape) if freeze_pooled else []
    return BatchNormPlan(mode=mode, momentum=momentum, freeze_pooled=freeze_pooled, pooled=pooled, source=source)


def _use_fixed_statistics(module: _BatchNorm, mean: Tensor, var: Tensor) -> None:
    """Eval-mode BatchNorm that normalizes with ``mean``/``var`` (registered as buffers)."""
    module.running_mean = mean.clone()
    module.running_var = var.clone()
    module.track_running_stats = True
    module.train(False)


class _EmaHook:
    """Forward pre-hook: fold the batch statistics into the layer's running statistics, then let the
    eval-mode layer normalize with them."""

    def __init__(self, momentum: float) -> None:
        self.momentum = momentum

    @torch.no_grad()
    def __call__(self, module: nn.Module, inputs: tuple[Any, ...]) -> None:
        x = inputs[0]
        mean, var = getattr(module, "running_mean", None), getattr(module, "running_var", None)
        if not isinstance(x, Tensor) or not isinstance(mean, Tensor) or not isinstance(var, Tensor):
            return
        dims = [0, *range(2, x.dim())]
        values = x.detach().float()
        mean.mul_(1.0 - self.momentum).add_(values.mean(dim=dims).to(mean.dtype), alpha=self.momentum)
        var.mul_(1.0 - self.momentum).add_(values.var(dim=dims, unbiased=False).to(var.dtype), alpha=self.momentum)


def apply_batchnorm_plan(model: nn.Module, plan: BatchNormPlan) -> dict[str, Any]:
    """Apply ``plan`` to a model already configured for ``norm`` or ``tent``.

    Call it before the adaptation wrapper snapshots the model state, so episodic resets restore the
    training (or starting EMA) statistics too. Returns a summary for the run manifest.
    """
    by_name = dict(batchnorm_layers(model))
    missing = [name for name in plan.pooled if name not in by_name]
    if missing:
        raise ValueError(f"BatchNorm plan names layers the model does not have: {missing}")
    fixed = []
    for name, module in by_name.items():
        stats = plan.source.get(name)
        if name in plan.pooled or (plan.mode == "source" and stats is not None):
            if stats is None:
                raise ValueError(f"no training statistics for BatchNorm layer {name!r}")
            _use_fixed_statistics(module, *stats)
            fixed.append(name)
        elif plan.mode == "ema" and stats is not None:
            _use_fixed_statistics(module, *stats)
            module.register_forward_pre_hook(_EmaHook(plan.momentum))
    return {**plan.summary(), "fixed_statistics_layers": len(fixed)}


__all__ = [
    "BN_STATS_MODES",
    "BatchNormPlan",
    "apply_batchnorm_plan",
    "batchnorm_layers",
    "find_pooled_batchnorms",
    "plan_batchnorm",
]
