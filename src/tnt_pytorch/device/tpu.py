"""TorchTPU device registration for TPU v4 hosts.

torch-tpu 0.3.0's PyTorch autoload gate counts only VFIO-exposed chips. TPU v4
VMs bind their local chips through the ``tpu_v4`` driver (``/dev/accel*``), so
the gate sees zero devices and the ``tpu`` device type never registers —
``torch.device("tpu")`` then fails before any accelerator work starts. When the
TorchTPU package is installed but the device type is missing, force the
registration once; afterwards ``torch.accelerator.current_accelerator()``
reports ``tpu`` and eager/compiled execution works normally.
"""

from __future__ import annotations

import torch


def ensure_tpu_registered() -> None:
    """Register the ``tpu`` device type when TorchTPU's autoload missed it."""
    if _registered():
        return
    try:
        from torch_tpu._loader import _init_device
    except ImportError:
        return  # no TorchTPU; resolve_device reports the standard RuntimeError
    _init_device("tpu")


def _registered() -> bool:
    try:
        torch.get_device_module("tpu")
    except Exception:
        return False
    return True


__all__ = ["ensure_tpu_registered"]
