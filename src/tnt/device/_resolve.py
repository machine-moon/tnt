"""Device resolution for CPU, CUDA, MPS, and TorchTPU, without silent fallback."""

import importlib.util
import re

import torch

from tnt._validate import check_type

_SPEC = re.compile(r"(auto|cpu|mps|cuda|tpu)(?::(\d+))?")


def resolve_device(spec: str = "auto") -> torch.device:
    """Resolve a device string to a usable device; an unavailable accelerator is an error.

    Args:
        spec: auto (current accelerator, else CPU), cpu, mps, cuda[:N], or tpu[:N].

    Returns:
        The device.

    Raises:
        TypeError: If spec is not a string.
        ValueError: If spec is not a known device.
        RuntimeError: If the backend is unavailable.
    """
    check_type(spec, str, "device")
    match = _SPEC.fullmatch(spec.strip().lower())
    if match is None:
        raise ValueError(f"unknown device {spec!r}; expected auto, cpu, mps, cuda[:N], or tpu[:N]")
    kind, index = match.group(1), None if match.group(2) is None else int(match.group(2))
    if kind == "auto":
        accelerator = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
        return accelerator or torch.device("cpu")
    if kind == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    if kind == "cuda" and (index or 0) >= torch.cuda.device_count():
        raise RuntimeError(f"{spec} is not available")
    if kind == "tpu":
        _register_tpu()
    return torch.device(kind) if index is None else torch.device(kind, index)


def _register_tpu() -> None:
    # torch-tpu 0.3 only autoloads for VFIO chips; TPU v4 binds /dev/accel*, so register it here.
    if importlib.util.find_spec("torch_tpu") is None:
        raise RuntimeError("TorchTPU is not installed; install torch-tpu on a TPU host")
    try:
        torch.get_device_module("tpu")
    except AttributeError, RuntimeError:
        from torch_tpu._loader import _init_device

        _init_device("tpu")
