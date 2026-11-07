"""Per-block gradient checkpointing for staged timm backbones."""

from collections.abc import Callable
from functools import partial
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from tnt._validate import check_type


def enable_gradient_checkpointing(model: nn.Module) -> nn.Module:
    """Recompute each block's activations during backward instead of storing them.

    Gradients are unchanged. Forward passes without gradients are not affected.

    Args:
        model: A timm model whose stages hold blocks, such as ConvNeXt; a stage without blocks is
            checkpointed whole.

    Returns:
        The same model.

    Raises:
        TypeError: If model is not a module.
        ValueError: If the model has no stages.
    """
    check_type(model, nn.Module, "model")
    stages = getattr(model, "stages", None)
    if not isinstance(stages, nn.Sequential):
        raise ValueError(f"{type(model).__name__} has no stages to checkpoint")
    for stage in stages:
        blocks = getattr(stage, "blocks", None)
        for module in blocks if isinstance(blocks, nn.Sequential) else (stage,):
            _checkpoint(module)
    return model


def _checkpoint(module: nn.Module) -> None:
    forward: Callable[..., Any] = module.forward

    def _checkpointed(*args: Any, **kwargs: Any) -> Any:
        if torch.is_grad_enabled():
            return checkpoint(partial(forward, **kwargs), *args, use_reentrant=False)
        return forward(*args, **kwargs)

    module.forward = _checkpointed
