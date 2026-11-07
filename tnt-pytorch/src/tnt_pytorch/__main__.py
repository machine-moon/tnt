"""Command line entry point for tnt-pytorch."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from tnt_pytorch.config import load_yaml
from tnt_pytorch.data.download import download_imagenet_c_weather
from tnt_pytorch.evaluate import run_benchmark, save_run


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tnt-pytorch", description="Tent on ImageNet-C weather")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="run a weather benchmark")
    eval_parser.add_argument("--config", type=Path, required=True)
    eval_parser.add_argument("--method", choices=("source", "norm", "tent"))
    eval_parser.add_argument("--device")
    eval_parser.add_argument("--seed", type=int)
    eval_parser.add_argument("--max-batches", type=int)
    eval_parser.add_argument("--num-examples", type=int)
    eval_parser.add_argument("--data-root", type=Path)
    eval_parser.add_argument("--output-dir", type=Path)
    eval_parser.add_argument("--overwrite", action="store_true", default=None)

    download_parser = subparsers.add_parser("download", help="download ImageNet-C weather")
    download_parser.add_argument("--root", type=Path, default=Path("data"))
    download_parser.add_argument("--force", action="store_true")

    subparsers.add_parser("info", help="show runtime information")
    args = parser.parse_args(argv)
    if args.command == "eval":
        return _eval(args)
    if args.command == "download":
        print(f"downloaded: {download_imagenet_c_weather(args.root, force=args.force)}")
        return 0
    return _info()


def _eval(args: argparse.Namespace) -> int:
    config = load_yaml(args.config)
    if args.device is not None:
        config.runtime.device = args.device
    if args.method is not None:
        config.adapt.method = args.method
    if args.seed is not None:
        config.runtime.seed = args.seed
    if args.max_batches is not None:
        config.runtime.max_batches = args.max_batches
    if args.num_examples is not None:
        config.data.num_examples = args.num_examples
    if args.data_root is not None:
        config.data.root = args.data_root
    if args.output_dir is not None:
        config.runtime.output_dir = args.output_dir
    if args.overwrite is not None:
        config.runtime.overwrite = args.overwrite
    config.validate()
    result = run_benchmark(config)
    run_dir = config.runtime.output_dir / f"imagenet-c_weather_{config.adapt.method}_seed{config.runtime.seed}"
    paths = save_run(run_dir, config, result, overwrite=config.runtime.overwrite)
    _print_results(result)
    print(f"artifacts: {paths['results']}")
    return 0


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


def _print_results(result) -> None:
    print(f"\nImageNet-C weather / {result.config['adapt']['method']}")
    print(f"{'corruption':<16} {'severity':>8} {'error':>9} {'accuracy':>9} {'entropy':>9}")
    for row in result.rows:
        print(
            f"{row.corruption:<16} {row.severity:>8} {row.metrics.error:>9.4f} "
            f"{row.metrics.accuracy:>9.4f} {row.metrics.entropy:>9.4f}"
        )
    print(f"mean error: {result.mean_error:.4f} | severity-5 mean error: {result.severity5_mean_error:.4f}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
