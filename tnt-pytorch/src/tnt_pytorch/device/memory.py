"""Peak accelerator memory helpers. Device-specific calls live here, inside the device package."""

from __future__ import annotations

import torch

_MIB = 1024 * 1024


def reset_peak_memory(device: torch.device) -> None:
    """Start a new peak-memory measurement window (no-op off CUDA)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device: torch.device) -> float:
    """Peak allocated tensor memory since the last reset, in MiB (0.0 off CUDA)."""
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) / _MIB


def allocated_memory_mb(device: torch.device) -> float:
    """Currently allocated tensor memory in MiB (0.0 off CUDA)."""
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    return torch.cuda.memory_allocated(device) / _MIB


__all__ = ["allocated_memory_mb", "peak_memory_mb", "reset_peak_memory"]
