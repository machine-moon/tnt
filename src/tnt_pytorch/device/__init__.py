"""All backend-specific PyTorch device code.

Resolution lives in :mod:`tnt_pytorch.device.resolve`; movement, seeding,
synchronization, autocast, and determinism live in :mod:`tnt_pytorch.device.runtime`.
"""

from tnt_pytorch.device.resolve import device_info, resolve_device
from tnt_pytorch.device.runtime import (
    autocast,
    compile_model,
    configure_determinism,
    move_batch,
    move_model,
    pin_memory,
    seed_everything,
    sync,
    synchronize,
)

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
    "synchronize",
]
