"""ResNet-50 and LeViT-256 grid from the COMP 4102 TENT experiment plan (Ashwin's runs).

Every model runs without TENT (the pretrained model, never updated) and with TENT, for seeds 46, 67 and 1101,
the weather corruptions fog, brightness, snow and frost, and severities 1-5: 120 runs per model, each on all
50,000 images of its ImageNet-C split, at batch 64 and learning rate 0.00025 (the TENT paper's ImageNet setup).
Every run starts from the pretrained weights. Uses the same library code as ``vitb_weather_grid.py``.

    python scripts/ashwin_weather_grid.py --model resnet50
    python scripts/ashwin_weather_grid.py --model levit --seeds 46 --corruptions fog --dry-run

Results (``--output``, default ``../ashwin-experiments``), one folder per run:

    <output>/<model>/config.yaml, adapted_params.json
    <output>/<model>/without-tnt/seed-46/fog/severity-1/trace.csv
    <output>/<model>/with-tnt/seed-46/fog/severity-1/trace.csv, best.pt

``trace.csv`` has one row per batch: ``step`` (images before the batch), ``acc`` (%), ``entropy`` (mean Shannon
entropy of the softmax), ``loss`` (mean cross-entropy against the labels, logged only), ``time`` (UNIX time when
the batch and its TENT update finished). ``best.pt`` is the model after adapting to the run's whole stream; load
it with ``load_best``. A run whose ``trace.csv`` exists is skipped, so rerunning resumes an interrupted grid; the
trace is written to ``trace.csv.partial`` and renamed when the run finishes.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch import nn

from tnt_pytorch.config import Config, dump_yaml
from tnt_pytorch.device import configure_determinism, move_model, resolve_device, seed_everything
from tnt_pytorch.evaluate import EvalMetrics, evaluate, reset, setup_adaptation, split_dataset, split_loader
from tnt_pytorch.experiments import load_experiment
from tnt_pytorch.models import build_model
from tnt_pytorch.tent import NORM_TYPES, configure_model, parameter_summary

PROJECT = Path(__file__).resolve().parents[1]
MODELS = {"resnet50": "resnet50.tv_in1k", "levit": "levit_256.fb_dist_in1k"}
METHODS = {"without-tnt": "source", "with-tnt": "tent"}
SEEDS = (46, 67, 1101)
CORRUPTIONS = ("fog", "brightness", "snow", "frost")
SEVERITIES = (1, 2, 3, 4, 5)
BATCH_SIZE = 64
LEARNING_RATE = 0.00025
TRACE_FIELDS = ("step", "acc", "entropy", "loss", "time")


@dataclass(frozen=True)
class Run:
    method: str  # without-tnt | with-tnt
    seed: int
    corruption: str
    severity: int

    def directory(self, root: Path) -> Path:
        return root / self.method / f"seed-{self.seed}" / self.corruption / f"severity-{self.severity}"


def plan_config(config: Config, args: argparse.Namespace) -> Config:
    """The plan's settings on top of the model's config (which pins the timm checkpoint and SGD settings)."""
    data = dataclasses.replace(
        config.data,
        corruptions=tuple(args.corruptions),
        severities=tuple(args.severities),
        num_examples=args.num_examples,
        skip_examples=0,
        order="shuffle",
        batch_size=BATCH_SIZE,
        num_workers=args.workers,
        drop_last=False,
    )
    if args.data is not None:
        data = dataclasses.replace(data, root=args.data)
    adapt = dataclasses.replace(config.adapt, lr=LEARNING_RATE, steps=1, episodic=False, epochs=1)
    runtime = dataclasses.replace(config.runtime, device=args.device, amp=False, deterministic=True, overwrite=False)
    planned = dataclasses.replace(config, data=data, adapt=adapt, runtime=runtime)
    planned.validate()
    return planned


def grid(args: argparse.Namespace) -> list[Run]:
    return [
        Run(method, seed, corruption, severity)
        for method in args.methods
        for seed in args.seeds
        for corruption in args.corruptions
        for severity in args.severities
    ]


def is_done(run: Run, root: Path, save_best: bool) -> bool:
    folder = run.directory(root)
    if not (folder / "trace.csv").is_file():
        return False
    return run.method != "with-tnt" or not save_best or (folder / "best.pt").is_file()


def adapted_params(model: nn.Module, name: str) -> dict:
    """Table T1: the parameters TENT updates (every normalization layer's scale and shift)."""
    summary = parameter_summary(model)
    by_type: dict[str, int] = {}
    for module in model.modules():
        if isinstance(module, NORM_TYPES):
            by_type[type(module).__name__] = by_type.get(type(module).__name__, 0) + 1
    return {
        "model": name,
        "adapted_parameters": summary["adaptable_parameters"],
        "total_parameters": summary["total_parameters"],
        "percent_of_total": 100.0 * summary["fraction"],
        "norm_layers": len(summary["norm_modules"]),
        "norm_layers_by_type": by_type,
        "parameter_tensors": summary["parameters"],
    }


def run_one(runner: nn.Module, model: nn.Module, spec, config: Config, run: Run, root: Path, device, save_best: bool):
    run_config = dataclasses.replace(config, runtime=dataclasses.replace(config.runtime, seed=run.seed))
    folder = run.directory(root)
    folder.mkdir(parents=True, exist_ok=True)
    seed_everything(run.seed, device)
    reset(runner)  # every run starts from the pretrained weights (and a fresh optimizer)
    dataset = split_dataset(run_config, spec, run.corruption, run.severity)
    loader = split_loader(dataset, run_config, device)
    partial = folder / "trace.csv.partial"
    started = time.perf_counter()
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(TRACE_FIELDS)

        def record(step: int, batch: EvalMetrics, finished: float) -> None:
            # called after the batch's forward pass and, with TENT, its update (the .item() calls before it wait
            # for the device), so ``finished`` is when the batch was done
            writer.writerow(
                (step, f"{100 * batch.accuracy:.4f}", f"{batch.entropy:.6f}", f"{batch.loss:.6f}", f"{finished:.6f}")
            )
            handle.flush()

        metrics = evaluate(
            runner,
            loader,
            device,
            logits_fn=spec.logits_fn,
            max_batches=run_config.runtime.max_batches,
            adapting=run.method == "with-tnt",
            amp=run_config.runtime.amp,
            on_batch_metrics=record,
        )
    if run.method == "with-tnt" and save_best:
        best = folder / "best.pt.partial"
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, best)
        os.replace(best, folder / "best.pt")
    os.replace(partial, folder / "trace.csv")
    print(
        f"  {run.method:<11} seed {run.seed:<5} {run.corruption:<10} sev {run.severity}  "
        f"acc {100 * metrics.accuracy:6.2f}%  entropy {metrics.entropy:.3f}  loss {metrics.loss:.3f}  "
        f"{metrics.examples} images in {time.perf_counter() - started:.1f}s",
        flush=True,
    )


def run_grid(args: argparse.Namespace) -> int:
    config_path = args.config or PROJECT / f"cfgs/{args.model}_weather.yaml"
    base, _ = load_experiment(config_path)
    if args.config is None and base.model.name != MODELS[args.model]:
        raise ValueError(f"{config_path} must pin {MODELS[args.model]}")
    config = plan_config(base, args)
    root = args.output / args.model
    runs = grid(args)
    todo = [run for run in runs if not is_done(run, root, args.save_best)]
    done = len(runs) - len(todo)
    print(f"{args.model}: {len(runs)} runs in the grid, {done} already done, {len(todo)} to run -> {root}")
    if args.dry_run:
        for run in runs:
            print(f"{'todo' if run in todo else 'done'}  {run.directory(root)}")
        return 0
    if not todo:
        return 0
    device = resolve_device(config.runtime.device)
    configure_determinism(config.runtime.deterministic)
    root.mkdir(parents=True, exist_ok=True)
    grid_settings = {"seeds": list(args.seeds), "methods": list(args.methods), "save_best": args.save_best}
    (root / "config.yaml").write_text(dump_yaml(config) + yaml.safe_dump({"grid": grid_settings}), encoding="utf-8")
    started = time.perf_counter()
    for method, adapt_method in METHODS.items():
        method_runs = [run for run in todo if run.method == method]
        if not method_runs:
            continue
        method_config = dataclasses.replace(config, adapt=dataclasses.replace(config.adapt, method=adapt_method))
        seed_everything(config.runtime.seed, device)
        model, spec = build_model(config.model)
        (root / "adapted_params.json").write_text(
            json.dumps(adapted_params(model, spec.name), indent=2) + "\n", encoding="utf-8"
        )
        model = move_model(model, device)
        runner, _ = setup_adaptation(model, method_config, spec)
        for run in method_runs:
            run_one(runner, model, spec, method_config, run, root, device, args.save_best)
        del runner, model
    print(f"{len(todo)} runs finished in {(time.perf_counter() - started) / 60:.1f} min")
    return 0


def load_best(model: nn.Module, path: str | Path) -> nn.Module:
    """Load a ``best.pt`` into a freshly built model of the same architecture.

    TENT drops BatchNorm's running statistics (it uses the test batch statistics), so the model is put in TENT's
    configuration first; the result predicts exactly like the adapted model did.
    """
    model = configure_model(model)
    model.load_state_dict(torch.load(Path(path), map_location="cpu", weights_only=True), strict=True)
    return model


def _csv(text: str, cast=str) -> list:
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--config", type=Path, help="base config (default: cfgs/<model>_weather.yaml)")
    parser.add_argument("--data", type=Path, help="folder that contains ImageNet-C/ (default: the config's data.root)")
    parser.add_argument("--output", type=Path, default=PROJECT.parent / "ashwin-experiments")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--methods", default="without-tnt,with-tnt")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--corruptions", default=",".join(CORRUPTIONS))
    parser.add_argument("--severities", default=",".join(map(str, SEVERITIES)))
    parser.add_argument("--num-examples", type=int, help="images per run (default: all 50,000)")
    parser.add_argument("--no-best", dest="save_best", action="store_false", help="do not save best.pt")
    parser.add_argument("--dry-run", action="store_true", help="list the runs and whether they are done")
    args = parser.parse_args(argv)
    args.methods = _csv(args.methods)
    if any(method not in METHODS for method in args.methods):
        parser.error(f"--methods must be from {list(METHODS)}")
    args.seeds = _csv(args.seeds, int)
    args.corruptions = _csv(args.corruptions)
    args.severities = _csv(args.severities, int)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    return run_grid(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
