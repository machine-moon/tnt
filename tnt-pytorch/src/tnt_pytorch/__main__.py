"""Command line entry point for tnt-pytorch.

tnt-pytorch run --config cfgs/levit_weather.yaml      # the experiment grid (see tnt_pytorch.experiments)
tnt-pytorch params --config cfgs/levit_weather.yaml   # parameters TENT adapts (table T1)
tnt-pytorch download --root data                      # ImageNet-C weather
tnt-pytorch info                                      # runtime / device
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from tnt_pytorch.data.download import download_imagenet_c_weather


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in ("run", "params"):
        from tnt_pytorch.experiments import main as experiments_main

        return experiments_main(args_list)
    parser = argparse.ArgumentParser(prog="tnt-pytorch", description="Tent on ImageNet-C weather")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("run", help="run the experiment grid (tnt-pytorch run --help)")
    subparsers.add_parser("params", help="parameters TENT adapts (tnt-pytorch params --help)")
    download_parser = subparsers.add_parser("download", help="download ImageNet-C weather")
    download_parser.add_argument("--root", type=Path, default=Path("data"))
    download_parser.add_argument("--force", action="store_true")
    subparsers.add_parser("info", help="show runtime information")
    args = parser.parse_args(args_list)
    if args.command == "download":
        print(f"downloaded: {download_imagenet_c_weather(args.root, force=args.force)}")
        return 0
    return _info()


def _info() -> int:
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


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
