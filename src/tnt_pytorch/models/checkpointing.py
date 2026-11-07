"""Gradient checkpointing for large backbones.

Recomputes block activations during backward instead of retaining them: the
gradients are identical, the activation memory drops to the block inputs.
Non-reentrant checkpointing replays a whole segment before backpropagating
through it, so segments must be individual blocks — stage-level wrapping still
materializes every block of the stage at once, which exhausts a 32 GiB chip at
batch 64 / 384px. Only the adapting (TENT) pass benefits — source runs execute
under ``inference_mode`` and skip checkpointing entirely.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def enable_gradient_checkpointing(model: nn.Module) -> nn.Module:
    """Checkpoint each block of a timm ConvNeXt-style ``stages`` container."""
    stages = getattr(model, "stages", None)
    if not isinstance(stages, nn.Sequential):
        return model
    for stage in stages:
        blocks = getattr(stage, "blocks", None)
        if isinstance(blocks, nn.Sequential):
            for block in blocks:
                _checkpoint_module(block)
        else:
            _checkpoint_module(stage)
    return model


def _checkpoint_module(module: nn.Module) -> None:
    forward: Callable[..., Any] = module.forward

    def checked(*args: Any, **kwargs: Any) -> Any:
        if torch.is_grad_enabled():
            return checkpoint(partial(forward, **kwargs), *args, use_reentrant=False)
        return forward(*args, **kwargs)

    module.forward = checked


__all__ = ["enable_gradient_checkpointing"]
