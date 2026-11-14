"""All backend-specific PyTorch device code."""

from __future__ import annotations

import importlib.util
import random
from contextlib import nullcontext
from typing import Any, ContextManager, cast

import numpy as np
import torch
from torch import Tensor, nn


def _accelerator() -> torch.device | None:
    try:
        if not torch.accelerator.is_available():
            return None
        accelerator = torch.accelerator.current_accelerator()
    except (AttributeError, RuntimeError):
        return None
    return torch.device(accelerator) if accelerator is not None else None


def _tpu_available() -> bool:
    if importlib.util.find_spec("torch_tpu") is None:
        return False
    accelerator = _accelerator()
    return accelerator is not None and accelerator.type == "tpu"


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
        index = _parse_index(value, "tpu")
        if not _tpu_available():
            raise RuntimeError("TorchTPU is not available; sync the TPU dependency group")
        return torch.device("tpu", index or 0)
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
    elif selected.type == "mps":
        info["name"] = torch.backends.mps.get_name()
    return info


def move_model(model: nn.Module, device: torch.device) -> nn.Module:
    return model.to(device)


def move_batch(batch: Any, device: torch.device) -> Any:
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


def sync(device: torch.device) -> None:
    """Wait for queued work on the device used for the timed operation."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "tpu":
        torch.accelerator.synchronize()


def pin_memory(device: torch.device) -> bool:
    return device.type == "cuda"


def autocast(device: torch.device, enabled: bool = False) -> ContextManager[Any]:
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    except (TypeError, RuntimeError):
        return nullcontext()


def compile_model(model: nn.Module, device: torch.device, enabled: bool = False) -> nn.Module:
    if not enabled:
        return model
    backend = "tpu" if device.type == "tpu" else None
    try:
        compiled = torch.compile(model, backend=backend) if backend else torch.compile(model)
        return cast(nn.Module, compiled)
    except (AttributeError, RuntimeError):
        return model


def configure_determinism(enabled: bool = True) -> None:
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
    "device_info",
    "move_batch",
    "move_model",
    "pin_memory",
    "resolve_device",
    "seed_everything",
    "sync",
]
