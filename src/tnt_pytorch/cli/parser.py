"""Argument parser for the ``tnt-pytorch`` command line."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser and subcommands."""
    parser = argparse.ArgumentParser(prog="tnt-pytorch", description="Tent on ImageNet-C weather")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="run a weather benchmark")
    eval_parser.add_argument("--config", type=Path, required=True)
    eval_parser.add_argument("--method", choices=("source", "norm", "tent"))
    eval_parser.add_argument("--corruption", help="restrict the run to one weather corruption")
    eval_parser.add_argument("--severity", type=int, choices=(1, 2, 3, 4, 5), help="restrict the run to one severity")
    eval_parser.add_argument("--device")
    eval_parser.add_argument("--seed", type=int)
    eval_parser.add_argument("--max-batches", type=int)
    eval_parser.add_argument("--num-examples", type=int)
    eval_parser.add_argument("--num-workers", type=int)
    eval_parser.add_argument("--data-root", type=Path)
    eval_parser.add_argument("--output-dir", type=Path)
    eval_parser.add_argument("--resume", action="store_true")
    eval_parser.add_argument("--overwrite", action="store_true", default=None)

    download_parser = subparsers.add_parser("download", help="download ImageNet-C weather")
    download_parser.add_argument("--root", type=Path, default=Path("data"))
    download_parser.add_argument("--force", action="store_true")
    download_parser.add_argument("--workers", type=int, default=8)

    subparsers.add_parser("info", help="show runtime information")
    return parser


__all__ = ["build_parser"]
