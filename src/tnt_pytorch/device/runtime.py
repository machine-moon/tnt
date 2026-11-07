"""Device movement, seeding, synchronization, and determinism."""

from __future__ import annotations

import os
import random
from contextlib import nullcontext
from typing import Any, ContextManager, cast

import numpy as np
import torch
from torch import Tensor, nn

# Read by cuBLAS on the first CUDA operation; needed for deterministic GEMMs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def move_model(model: nn.Module, device: torch.device) -> nn.Module:
    """Move a model to the target device."""
    return model.to(device)


def move_batch(batch: Any, device: torch.device) -> Any:
    """Recursively move tensors in a batch to the target device."""
    if isinstance(batch, Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {key: move_batch(value, device) for key, value in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(move_batch(value, device) for value in batch)
    return batch


def seed_everything(seed: int, device: torch.device | None = None) -> None:
    """Seed Python, NumPy, PyTorch, and the selected accelerator."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device is not None and device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    elif device is not None and device.type == "tpu":
        tpu = getattr(torch, "tpu", None)
        if tpu is not None and hasattr(tpu, "manual_seed_all"):
            tpu.manual_seed_all(seed)


def sync() -> None:
    """Synchronize the active accelerator when supported."""
    try:
        torch.accelerator.synchronize()
    except (AttributeError, RuntimeError):
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def synchronize(device: torch.device) -> None:
    """Synchronize accelerator work when the backend needs an explicit barrier."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def pin_memory(device: torch.device) -> bool:
    """Whether DataLoader pinned memory is useful for this device."""
    return device.type == "cuda"


def autocast(device: torch.device, enabled: bool = False) -> ContextManager[Any]:
    """Return an autocast context for the target device, or a no-op."""
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    except (TypeError, RuntimeError):
        return nullcontext()


def compile_model(model: nn.Module, device: torch.device, enabled: bool = False) -> nn.Module:
    """Optionally compile a model, falling back to eager execution."""
    if not enabled:
        return model
    backend = "tpu" if device.type == "tpu" else None
    try:
        compiled = torch.compile(model, backend=backend) if backend else torch.compile(model)
        return cast(nn.Module, compiled)
    except (AttributeError, RuntimeError):
        return model


def configure_determinism(enabled: bool = True) -> None:
    """Enable deterministic algorithms and disable cuDNN autotuning."""
    if not enabled:
        return
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, RuntimeError):
        pass
    cudnn = getattr(torch.backends, "cudnn", None)
    if cudnn is not None:
        cudnn.benchmark = False
        cudnn.deterministic = True


__all__ = [
    "autocast",
    "compile_model",
    "configure_determinism",
    "move_batch",
    "move_model",
    "pin_memory",
    "seed_everything",
    "sync",
    "synchronize",
]
