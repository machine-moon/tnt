"""Seeding, determinism, mixed precision, and synchronization."""

import os
import random
from contextlib import AbstractContextManager, nullcontext

import numpy as np
import torch

from tnt._validate import check, check_int


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch on every device.

    Args:
        seed: Seed from 0 to 4294967295.

    Raises:
        TypeError: If seed is not an integer.
        ValueError: If seed is out of range.
    """
    check(check_int(seed, "seed", minimum=0) < 2**32, f"seed must be below 2**32, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_determinism() -> None:
    """Prefer deterministic kernels, warning where none exists, and disable autotuning."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def autocast(device: torch.device, enabled: bool) -> AbstractContextManager[object]:
    """Return a bfloat16 autocast context, or a no-op when disabled or unsupported.

    Args:
        device: The device the forward pass runs on.
        enabled: Whether to autocast.

    Returns:
        The context manager.
    """
    if not enabled:
        return nullcontext()
    try:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    except RuntimeError:
        return nullcontext()


def synchronize(device: torch.device) -> None:
    """Wait for queued CUDA work so timings measure compute.

    Args:
        device: The device; other backends need no barrier.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
