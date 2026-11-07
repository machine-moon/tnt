"""``tnt-pytorch info`` command implementation."""

from __future__ import annotations


def run_info() -> int:
    """Print package, torch, and auto-device information."""
    import torch

    from tnt_pytorch import __version__
    from tnt_pytorch.device import device_info, resolve_device

    print(f"tnt-pytorch {__version__}")
    print(f"torch {torch.__version__}")
    try:
        device = resolve_device("auto")
        print(f"auto device: {device}")
        print(device_info(device))
    except Exception as error:  # pragma: no cover
        print(f"auto device unavailable: {error}")
    return 0


__all__ = ["run_info"]
