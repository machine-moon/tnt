"""Command-line entry point."""

from __future__ import annotations

from collections.abc import Sequence

from tnt_pytorch.cli.eval import run_eval
from tnt_pytorch.cli.info import run_info
from tnt_pytorch.cli.parser import build_parser
from tnt_pytorch.data.download import download_imagenet_c_weather


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch ``eval``, ``download``, and ``info`` subcommands."""
    args = build_parser().parse_args(argv)
    if args.command == "eval":
        return run_eval(args)
    if args.command == "download":
        print(f"downloaded: {download_imagenet_c_weather(args.root, force=args.force, workers=args.workers)}")
        return 0
    return run_info()


__all__ = ["main"]
