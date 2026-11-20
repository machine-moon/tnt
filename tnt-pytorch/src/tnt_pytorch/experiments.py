"""Experiment grid from the COMP 4102 TENT experiment plan.

Every model runs without TENT (the pretrained model, never updated) and with TENT, for every seed,
weather corruption and severity. Each (method, seed, corruption, severity) is one run, and every run
starts from the pretrained weights. A run writes one ``trace.csv`` (one row per batch) and, with TENT,
``best.pt`` (the model after adapting to that run's whole stream):

    <runtime.output_dir>/<experiment.key>/
        config.yaml            the resolved config of the grid
        adapted_params.json    parameters TENT updates: count and % of the model (table T1)
        without-tnt/seed-46/fog/severity-1/trace.csv
        with-tnt/seed-46/fog/severity-1/trace.csv
        with-tnt/seed-46/fog/severity-1/best.pt
        ...

``trace.csv`` columns: ``step`` (images processed before the batch), ``acc`` (batch accuracy, %),
``entropy`` (mean Shannon entropy of the batch's softmax), ``loss`` (mean cross-entropy against the
labels, logged only and never used to update), ``time`` (UNIX time when the batch, including the TENT
update, finished).

    python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml
    python -m tnt_pytorch.experiments run --config cfgs/resnet50_weather.yaml --seeds 46 --corruptions fog
    python -m tnt_pytorch.experiments params --config cfgs/levit_weather.yaml

A run whose ``trace.csv`` already exists is skipped, so an interrupted grid resumes where it stopped
(``--overwrite`` reruns it). The trace is written to ``trace.csv.partial`` while the run is going and
renamed when it finishes, so a half-written trace is never mistaken for a finished one.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TextIO

import torch
import yaml
from torch import nn

from tnt_pytorch.config import Config, config_from_dict, dump_yaml
from tnt_pytorch.device import configure_determinism, move_model, resolve_device, seed_everything
from tnt_pytorch.evaluate import evaluate as evaluate_stream
from tnt_pytorch.evaluate import (
    reset,
    resolve_preprocessing,
    setup_adaptation,
    split_dataset,
    split_loader,
)
from tnt_pytorch.models import ModelSpec, build_model
from tnt_pytorch.tent import NORM_TYPES, configure_model, parameter_summary, softmax_entropy

METHOD_DIRS = {"source": "without-tnt", "tent": "with-tnt"}
METHOD_ALIASES = {"source": "source", "without-tnt": "source", "tent": "tent", "with-tnt": "tent"}
TRACE_FIELDS = ("step", "acc", "entropy", "loss", "time")
DEFAULT_SEEDS = (46, 67, 1101)


@dataclass
class ExperimentConfig:
    """The grid on top of ``Config``: which model folder, methods and seeds."""

    key: str | None = None  # model folder under runtime.output_dir, e.g. "levit"; default: config file stem
    methods: tuple[str, ...] = ("source", "tent")
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    save_best: bool = True  # with TENT: save the adapted model of every run to best.pt

    def validate(self) -> None:
        if not self.methods or any(method not in ("source", "tent") for method in self.methods):
            raise ValueError("experiment.methods must be source (without TENT) and/or tent (with TENT)")
        if not self.seeds or any(seed < 0 for seed in self.seeds):
            raise ValueError("experiment.seeds must be non-negative integers")


@dataclass(frozen=True)
class RunKey:
    """One leaf of the grid."""

    method: str
    seed: int
    corruption: str
    severity: int

    def directory(self, root: Path) -> Path:
        return root / METHOD_DIRS[self.method] / f"seed-{self.seed}" / self.corruption / f"severity-{self.severity}"


@dataclass
class TraceWriter:
    """``evaluate`` observer that appends one ``trace.csv`` row after every batch."""

    path: Path
    step: int = 0
    rows: int = 0
    _handle: TextIO | None = field(default=None, repr=False)
    _writer: Any = field(default=None, repr=False)

    @property
    def partial(self) -> Path:
        return self.path.with_name(self.path.name + ".partial")

    def begin(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.step = 0
        self.rows = 0
        self._handle = self.partial.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._handle)
        self._writer.writerow(TRACE_FIELDS)

    def batch(self, inputs: torch.Tensor, targets: torch.Tensor, logits: torch.Tensor, seconds: float) -> None:
        if self._handle is None:
            raise RuntimeError("TraceWriter.begin() was not called")
        finished = time.time()  # evaluate() synchronized the device after the step, so this batch is done
        logits = logits.float()
        size = int(targets.numel())
        acc = 100.0 * float((logits.argmax(dim=1) == targets).float().mean().item())
        entropy = float(softmax_entropy(logits, dim=1).mean().item())
        loss = float(torch.nn.functional.cross_entropy(logits, targets).item())
        self._writer.writerow((self.step, f"{acc:.4f}", f"{entropy:.6f}", f"{loss:.6f}", f"{finished:.6f}"))
        self._handle.flush()
        self.step += size
        self.rows += 1

    def end(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def finish(self) -> None:
        """Mark the run as complete: ``trace.csv.partial`` -> ``trace.csv``."""
        os.replace(self.partial, self.path)


def model_key(config_path: str | Path | None, exp: ExperimentConfig) -> str:
    if exp.key:
        return exp.key
    if config_path is None:
        raise ValueError("experiment.key is required when no config file is given")
    return Path(config_path).stem.removesuffix("_weather")


def grid(config: Config, exp: ExperimentConfig) -> list[RunKey]:
    """Every run of the grid, in execution order (method, seed, corruption, severity)."""
    return [
        RunKey(method, seed, corruption, severity)
        for method in exp.methods
        for seed in exp.seeds
        for corruption in config.data.corruptions
        for severity in config.data.severities
    ]


def is_done(run_dir: Path, method: str, exp: ExperimentConfig) -> bool:
    if not (run_dir / "trace.csv").is_file():
        return False
    return method != "tent" or not exp.save_best or (run_dir / "best.pt").is_file()


def adapted_params(model: nn.Module, name: str) -> dict[str, Any]:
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


def with_seed(config: Config, seed: int) -> Config:
    return dataclasses.replace(config, runtime=dataclasses.replace(config.runtime, seed=seed))


def with_method(config: Config, method: str) -> Config:
    return dataclasses.replace(config, adapt=dataclasses.replace(config.adapt, method=method))  # type: ignore[arg-type]


def write_metadata(root: Path, config: Config, exp: ExperimentConfig, params: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    exp_dict = {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(exp).items()}
    (root / "config.yaml").write_text(dump_yaml(config) + yaml.safe_dump({"experiment": exp_dict}), encoding="utf-8")
    (root / "adapted_params.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")


def run_grid(
    config: Config,
    exp: ExperimentConfig,
    key: str,
    *,
    log: Any = print,
) -> list[dict[str, Any]]:
    """Run every missing leaf of the grid and return one summary per run that was executed."""
    config.validate()
    exp.validate()
    root = Path(config.runtime.output_dir) / key
    device = resolve_device(config.runtime.device)
    configure_determinism(config.runtime.deterministic)
    runs = grid(config, exp)
    todo = [run for run in runs if config.runtime.overwrite or not is_done(run.directory(root), run.method, exp)]
    log(f"{key}: {len(runs)} runs in the grid, {len(runs) - len(todo)} already done, {len(todo)} to run -> {root}")
    summaries: list[dict[str, Any]] = []
    if not todo:
        return summaries
    for method in exp.methods:
        method_runs = [run for run in todo if run.method == method]
        if not method_runs:
            continue
        method_config = with_method(config, method)
        seed_everything(config.runtime.seed, device)
        model, spec = build_model(config.model)
        if not summaries:
            write_metadata(root, config, exp, adapted_params(model, spec.name))
        model = move_model(model, device)
        runner, _ = setup_adaptation(model, method_config, spec)
        preprocessing = resolve_preprocessing(method_config, spec)
        for run in method_runs:
            summaries.append(_run_one(runner, model, spec, method_config, exp, run, root, device, preprocessing, log))
        del runner, model
    return summaries


def _run_one(
    runner: nn.Module,
    model: nn.Module,
    spec: ModelSpec,
    config: Config,
    exp: ExperimentConfig,
    run: RunKey,
    root: Path,
    device: torch.device,
    preprocessing: Any,
    log: Any,
) -> dict[str, Any]:
    run_config = with_seed(config, run.seed)
    run_dir = run.directory(root)
    seed_everything(run.seed, device)
    reset(runner)  # every run starts from the pretrained weights (and a fresh optimizer)
    dataset = split_dataset(run_config, spec, run.corruption, run.severity, preprocessing)
    loader = split_loader(dataset, run_config, device)
    trace = TraceWriter(run_dir / "trace.csv")
    started = time.perf_counter()
    metrics = evaluate_stream(
        runner,
        loader,
        device,
        logits_fn=spec.logits_fn,
        max_batches=run_config.runtime.max_batches,
        adapting=run.method == "tent",
        amp=run_config.runtime.amp,
        observer=trace,
    )
    if run.method == "tent" and exp.save_best:
        best = run_dir / "best.pt"
        partial = best.with_name("best.pt.partial")
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, partial)
        os.replace(partial, best)
    trace.finish()
    seconds = time.perf_counter() - started
    log(
        f"  {METHOD_DIRS[run.method]:<11} seed {run.seed:<5} {run.corruption:<10} sev {run.severity}  "
        f"acc {100 * metrics.accuracy:6.2f}%  entropy {metrics.entropy:.3f}  loss {metrics.loss:.3f}  "
        f"{metrics.examples} images in {seconds:.1f}s"
    )
    return {
        **asdict(run),
        "examples": metrics.examples,
        "accuracy": metrics.accuracy,
        "entropy": metrics.entropy,
        "loss": metrics.loss,
        "batches": trace.rows,
        "seconds": seconds,
        "dir": str(run_dir),
    }


def load_best(model: nn.Module, path: str | Path) -> nn.Module:
    """Load a ``best.pt`` into a freshly built model of the same architecture.

    TENT drops BatchNorm's running statistics (it uses the test batch statistics), so the model is put
    in TENT's configuration first; the result predicts exactly like the adapted model did.
    """
    model = configure_model(model)
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model


def set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cursor = data
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value


_EXPONENT_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")


def parse_override_value(raw: str) -> Any:
    """YAML value of a ``--set`` override; ``1e-5`` (which YAML 1.1 reads as a string) is a float."""
    text = raw.strip()
    if _EXPONENT_NUMBER.fullmatch(text):
        return float(text)
    return yaml.safe_load(raw)


def load_experiment(path: str | Path, overrides: Sequence[str] = ()) -> tuple[Config, ExperimentConfig]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for item in overrides:
        key, separator, raw = item.partition("=")
        if not separator or not key:
            raise ValueError(f"override must look like key=value, got {item!r}")
        set_dotted(data, key.strip(), parse_override_value(raw))
    raw_exp = dict(data.pop("experiment", None) or {})
    unknown = set(raw_exp) - set(ExperimentConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown experiment fields: {sorted(unknown)}")
    if "methods" in raw_exp:
        raw_exp["methods"] = tuple(_method(item) for item in raw_exp["methods"])
    if "seeds" in raw_exp:
        raw_exp["seeds"] = tuple(int(item) for item in raw_exp["seeds"])
    return config_from_dict(data), ExperimentConfig(**raw_exp)


def _method(name: str) -> str:
    try:
        return METHOD_ALIASES[str(name).strip()]
    except KeyError:
        raise ValueError(f"unknown method {name!r}: use without-tnt/source or with-tnt/tent") from None


def _csv(value: str | None) -> list[str] | None:
    return [item.strip() for item in value.split(",") if item.strip()] if value else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tnt_pytorch.experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="run the grid (skips runs that already have a trace.csv)")
    params_parser = sub.add_parser("params", help="print the parameters TENT adapts (table T1)")
    for command_parser in (run_parser, params_parser):
        command_parser.add_argument("--config", type=Path, required=True)
        command_parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    run_parser.add_argument("--methods", help="comma list: without-tnt,with-tnt (default: both)")
    run_parser.add_argument("--seeds", help="comma list (default: 46,67,1101)")
    run_parser.add_argument("--corruptions", help="comma list (default: fog,brightness,snow,frost)")
    run_parser.add_argument("--severities", help="comma list (default: 1,2,3,4,5)")
    run_parser.add_argument("--out", type=Path, help="experiments root (default: runtime.output_dir)")
    run_parser.add_argument("--overwrite", action="store_true", help="rerun runs that are already done")
    run_parser.add_argument("--dry-run", action="store_true", help="list the runs that would execute")
    args = parser.parse_args(argv)

    config, exp = load_experiment(args.config, args.overrides)
    key = model_key(args.config, exp)
    if args.command == "params":
        model, spec = build_model(config.model)
        params = adapted_params(model, spec.name)
        print(
            f"{spec.name}: TENT adapts {params['adapted_parameters']:,} of {params['total_parameters']:,} "
            f"parameters ({params['percent_of_total']:.3f}%) in {params['norm_layers']} normalization layers "
            f"{params['norm_layers_by_type']}"
        )
        return 0

    if args.methods:
        exp.methods = tuple(_method(item) for item in _csv(args.methods) or [])
    if args.seeds:
        exp.seeds = tuple(int(item) for item in _csv(args.seeds) or [])
    if args.corruptions:
        config.data.corruptions = tuple(_csv(args.corruptions) or [])
    if args.severities:
        config.data.severities = tuple(int(item) for item in _csv(args.severities) or [])
    if args.out is not None:
        config.runtime.output_dir = args.out
    if args.overwrite:
        config.runtime.overwrite = True
    if args.dry_run:
        config.validate()
        exp.validate()
        root = Path(config.runtime.output_dir) / key
        for run in grid(config, exp):
            done = not config.runtime.overwrite and is_done(run.directory(root), run.method, exp)
            print(f"{'done' if done else 'todo'}  {run.directory(root)}")
        return 0
    started = time.perf_counter()
    summaries = run_grid(config, exp, key)
    print(f"{len(summaries)} runs finished in {(time.perf_counter() - started) / 60:.1f} min")
    return 0


__all__ = [
    "DEFAULT_SEEDS",
    "ExperimentConfig",
    "METHOD_DIRS",
    "RunKey",
    "TRACE_FIELDS",
    "TraceWriter",
    "adapted_params",
    "grid",
    "load_best",
    "load_experiment",
    "main",
    "model_key",
    "run_grid",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
