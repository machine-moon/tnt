"""Grad-CAM (Selvaraju et al., ICCV 2017): where a classifier's evidence for a class comes from.

For a chosen layer with a spatial grid, the heatmap is ``relu(sum_c w_c * A_c)``, where ``A_c`` are the
layer's feature maps and ``w_c`` is the spatial mean of the gradient of the class score with respect to
``A_c``. It is upsampled to the image size and scaled to [0, 1].

Token outputs ``[batch, tokens, channels]`` are reshaped to a square grid; a leading class token (ViT)
is dropped. LeViT's last stage is a 4x4 grid, so its heatmaps are coarse — say so when showing them.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional

from tnt_pytorch.tent import extract_logits

# Default target layer per timm model family (the last stage with a spatial grid).
DEFAULT_LAYERS = {
    "levit": "stages.2",
    "mobilevitv2": "stages.4",
    "edgenext": "stages.3",
    "resnet": "layer4",
    "vit_": "blocks.11",
    "tiny": "features.4",
}


def default_layer(model_name: str) -> str:
    for prefix, layer in DEFAULT_LAYERS.items():
        if model_name.startswith(prefix):
            return layer
    raise ValueError(f"no default Grad-CAM layer for {model_name!r}; pass one explicitly")


def as_grid(activation: Tensor) -> Tensor:
    """``[B, C, H, W]`` unchanged; ``[B, N, C]`` tokens -> ``[B, C, h, w]`` (dropping a class token)."""
    if activation.dim() == 4:
        return activation
    if activation.dim() != 3:
        raise ValueError(f"cannot make a spatial grid from shape {tuple(activation.shape)}")
    tokens = activation.shape[1]
    side = math.isqrt(tokens)
    if side * side != tokens:
        side = math.isqrt(tokens - 1)
        if side * side != tokens - 1:
            raise ValueError(f"{tokens} tokens are not a square grid (with or without a class token)")
        activation = activation[:, 1:]
    return activation.transpose(1, 2).reshape(activation.shape[0], -1, side, side)


def grad_cam(
    model: nn.Module,
    inputs: Tensor,
    layer: str,
    *,
    target: Tensor | None = None,
    logits_fn: Any = None,
) -> tuple[Tensor, Tensor]:
    """Heatmaps ``[B, H, W]`` in [0, 1] for ``target`` classes (default: the predicted class), plus logits.

    The model is used as it is (call ``model.eval()`` first); no parameter is changed.
    """
    module = dict(model.named_modules()).get(layer)
    if module is None:
        raise ValueError(f"model has no layer named {layer!r}")
    store: dict[str, Tensor] = {}

    def keep(_module: nn.Module, _inputs: Any, output: Any) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        tensor.retain_grad()
        store["activation"] = tensor

    handle = module.register_forward_hook(keep)
    try:
        with torch.enable_grad():
            x = inputs.detach().requires_grad_(True)  # gives the graph a leaf even if all weights are frozen
            logits = extract_logits(model(x), logits_fn)
            classes = logits.argmax(dim=1) if target is None else target.to(logits.device)
            score = logits.gather(1, classes.view(-1, 1)).sum()
            model.zero_grad(set_to_none=True)
            score.backward()
    finally:
        handle.remove()
    activation = store["activation"]
    if activation.grad is None:
        raise RuntimeError(f"no gradient reached layer {layer!r}")
    grid = as_grid(activation.detach())
    grads = as_grid(activation.grad.detach())
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = functional.relu((weights * grid).sum(dim=1, keepdim=True))
    cam = functional.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    low, high = flat.min(dim=1).values, flat.max(dim=1).values
    cam = (cam - low.view(-1, 1, 1)) / (high - low).clamp_min(1e-12).view(-1, 1, 1)
    return cam, logits.detach()


__all__ = ["DEFAULT_LAYERS", "as_grid", "default_layer", "grad_cam"]
