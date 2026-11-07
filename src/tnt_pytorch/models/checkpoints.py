"""Portable model checkpoint input and output."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
from torch import nn


def load_checkpoint(model: nn.Module, path: str | Path) -> nn.Module:
    """Load a torch state dict or a safetensors checkpoint."""
    source = Path(path)
    if source.suffix == ".safetensors":
        from safetensors.torch import load_file

        payload: Any = load_file(str(source))
    else:
        payload = torch.load(source, map_location="cpu", weights_only=True)

    if isinstance(payload, dict) and "state_dict" in payload:
        payload = cast(dict[str, torch.Tensor], payload["state_dict"])
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint {path} does not contain a state dict")

    model.load_state_dict(payload, strict=True)
    return model


def save_checkpoint(model: nn.Module, path: str | Path) -> Path:
    """Save a model state dict as safetensors."""
    from safetensors.torch import save_file

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    save_file(state, str(destination))
    return destination


__all__ = ["load_checkpoint", "save_checkpoint"]
