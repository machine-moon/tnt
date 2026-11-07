"""Device resolution and runtime information."""

from __future__ import annotations

import importlib.util
from typing import Any

import torch

from tnt_pytorch.device.tpu import ensure_tpu_registered


def _accelerator() -> torch.device | None:
    try:
        if not torch.accelerator.is_available():
            return None
        accelerator = torch.accelerator.current_accelerator()
    except (AttributeError, RuntimeError):
        return None
    return torch.device(accelerator) if accelerator is not None else None


def _tpu_available() -> bool:
    """TorchTPU registers the ``tpu`` device via PyTorch's autoload mechanism."""
    return importlib.util.find_spec("torch_tpu") is not None


def _parse_index(value: str, prefix: str) -> int | None:
    if value == prefix:
        return None
    _, separator, index = value.partition(":")
    if separator != ":" or not index.isdigit():
        raise ValueError(f"invalid device {value!r}; expected {prefix} or {prefix}:N")
    return int(index)


def resolve_device(spec: str | torch.device = "auto") -> torch.device:
    """Resolve CPU, CUDA, MPS, or TorchTPU without silent fallback."""
    if isinstance(spec, torch.device):
        return spec
    if not isinstance(spec, str) or not spec:
        raise ValueError("device must be a non-empty string or torch.device")

    value = spec.strip().lower()
    if value == "auto":
        return _accelerator() or torch.device("cpu")
    if value == "cpu":
        return torch.device("cpu")
    if value == "mps":
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError("MPS is not available")
        return torch.device("mps")
    if value.startswith("cuda"):
        index = _parse_index(value, "cuda")
        if not torch.cuda.is_available() or (index is not None and index >= torch.cuda.device_count()):
            raise RuntimeError("CUDA is not available")
        return torch.device("cuda", index or 0)
    if value.startswith("tpu"):
        if not _tpu_available():
            raise RuntimeError("TorchTPU is not available; install torch-tpu on a TPU host")
        ensure_tpu_registered()
        index = _parse_index(value, "tpu")
        return torch.device("tpu", index) if index is not None else torch.device("tpu")
    raise ValueError(f"unknown device {spec!r}")


def device_info(device: torch.device | None = None) -> dict[str, Any]:
    """Return JSON-friendly runtime information."""
    selected = resolve_device("auto") if device is None else device
    info: dict[str, Any] = {
        "device": str(selected),
        "type": selected.type,
        "index": selected.index,
        "torch": torch.__version__,
    }
    if selected.type == "cuda":
        info["name"] = torch.cuda.get_device_name(selected)
    return info


__all__ = ["device_info", "resolve_device"]
