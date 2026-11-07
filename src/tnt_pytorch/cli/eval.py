"""``tnt-pytorch eval`` command implementation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from tnt_pytorch.config import Config, load_yaml
from tnt_pytorch.evaluation import run_benchmark, save_run


def run_eval(args: argparse.Namespace) -> int:
    """Load a config, apply CLI overrides, run, and save artifacts."""
    config = load_yaml(args.config)
    _apply_overrides(config, args)
    config.validate()

    run_dir = config.runtime.output_dir / _run_name(config)
    _prepare_output(run_dir, overwrite=args.overwrite, resume=args.resume)

    result = run_benchmark(config, output_dir=run_dir, resume=args.resume)
    paths = save_run(run_dir, config, result, overwrite=config.runtime.overwrite, resume=args.resume)
    _print_results(json.loads(paths["results"].read_text(encoding="utf-8")))
    print(f"artifacts: {paths['results']}")
    return 0


def _run_name(config: Config) -> str:
    """Run directory name; single-cell runs carry their cell in the name."""
    name = f"imagenet-c_weather_{config.adapt.method}_seed{config.runtime.seed}"
    if len(config.data.corruptions) == 1 and len(config.data.severities) == 1:
        name += f"_{config.data.corruptions[0]}_{config.data.severities[0]}"
    return name


def _apply_overrides(config: Config, args: argparse.Namespace) -> None:
    if args.corruption is not None:
        config.data.corruptions = (args.corruption,)
    if args.severity is not None:
        config.data.severities = (args.severity,)
    overrides: list[tuple[Any, str, Any]] = [
        (config.runtime, "device", args.device),
        (config.adapt, "method", args.method),
        (config.runtime, "seed", args.seed),
        (config.runtime, "max_batches", args.max_batches),
        (config.data, "num_examples", args.num_examples),
        (config.data, "num_workers", args.num_workers),
        (config.data, "root", args.data_root),
        (config.runtime, "output_dir", args.output_dir),
        (config.runtime, "overwrite", args.overwrite),
    ]
    for target, field, value in overrides:
        if value is not None:
            setattr(target, field, value)


def _prepare_output(run_dir: Path, *, overwrite: bool, resume: bool) -> None:
    if overwrite:
        shutil.rmtree(run_dir, ignore_errors=True)
    elif run_dir.exists() and not resume:
        raise FileExistsError(f"output directory exists: {run_dir}; use --resume or --overwrite")


def _print_results(result: dict[str, Any]) -> None:
    print(f"\nImageNet-C weather / {result['config']['adapt']['method']}")
    print(f"{'corruption':<16} {'severity':>8} {'error':>9} {'accuracy':>9} {'f1_w':>9} {'f1_m':>9} {'entropy':>9}")
    for values in result["rows"]:
        print(
            f"{values['corruption']:<16} {values['severity']:>8} {values['error']:>9.4f} "
            f"{values['accuracy']:>9.4f} {values['f1_weighted']:>9.4f} "
            f"{values['f1_macro']:>9.4f} {values['entropy']:>9.4f}"
        )
    print(f"mean error: {result['mean_error']:.4f} | severity-5 mean error: {result['severity5_mean_error']:.4f}")


__all__ = ["run_eval"]
