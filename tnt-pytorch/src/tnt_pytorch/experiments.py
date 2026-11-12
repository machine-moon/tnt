"""Experiment runner for "Optimizing TENT for Edge Devices" (project_plan_TENT_only.md, section 8).

One config in, results out. Three commands:

    # accuracy run (experiments 1, 2, 3, 5, 6): metrics.csv, results.json, per-image predictions
    python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml \\
        --set adapt.method=tent --set data.batch_size=4 --name levit_e3_tent_bs4
    # cost profile (experiment 4): plain inference vs adaptation, phase split, memory split
    python -m tnt_pytorch.experiments profile --config cfgs/levit_weather.yaml \\
        --set data.batch_size=1 --name levit_e4_tent_bs1
    # per-layer BatchNorm statistics (experiment 7): forward passes only
    python -m tnt_pytorch.experiments bnstats --config cfgs/levit_weather.yaml --name levit_e7

``scripts/plan.py`` prints every command of the plan. The YAML is the normal ``Config`` plus an
optional top-level ``experiment:`` block (``ExperimentConfig``). ``--set a.b=value`` overrides any key;
values are parsed as YAML, except that numbers in exponent form (``1e-5``) are always numbers.

Methods (``adapt.method``): ``source`` (no adaptation), ``norm`` (BatchNorm statistics from the test
batch, no gradient step), ``tent``. The two modifications are ``experiment.bn_stats=blend`` with
``experiment.bn_blend_alpha`` (Modification 1) and ``experiment.adapt_every`` (Modification 2); Modified
TENT is both together, with alpha and k chosen on the tuning subset (``scripts/choose_modified.py``).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import re
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from tnt_pytorch.bn_stats import BN_STATS_MODES, BatchNormPlan, plan_batchnorm
from tnt_pytorch.config import Config, config_from_dict, dump_yaml
from tnt_pytorch.device import configure_determinism, device_info, move_model, resolve_device, seed_everything, sync
from tnt_pytorch.device.memory import allocated_memory_mb, peak_memory_mb, reset_peak_memory
from tnt_pytorch.evaluate import run_schedule, setup_adaptation, split_dataset, split_loader
from tnt_pytorch.measure import PhaseTimer, StreamRecorder, norm_scale_probe, optimizer_state_mb, tensors_mb
from tnt_pytorch.models import ModelSpec, build_model
from tnt_pytorch.tent import extract_logits
from tnt_pytorch.tent_variants import IntermittentAdaptation, select_params

METRIC_FIELDS = (
    "run",
    "model",
    "method",
    "variant",
    "bn_stats",
    "bn_blend_alpha",
    "adapt_every",
    "batch_size",
    "lr",
    "corruption",
    "severity",
    "examples",
    "skip_examples",
    "error",
    "accuracy",
    "entropy",
    "collapse_rate",
    "mean_confidence",
    "track_norm",
    "probe_first",
    "probe_last",
    "batches",
    "mean_batch_ms",
    "median_batch_ms",
    "images_per_s",
    "peak_memory_mb",
    "baseline_memory_mb",
    "trainable_params",
    "manifest",
)


@dataclass
class ExperimentConfig:
    """Options on top of ``Config`` for the plan's experiments."""

    name: str | None = None
    # Modification 1: where BatchNorm statistics come from during norm/tent (see ``bn_stats``):
    # "batch" (TENT default), "source" (training statistics) or "blend" (alpha * training +
    # (1 - alpha) * batch). alpha = 0 is plain TENT, alpha = 1 is "source".
    bn_stats: str = "batch"
    bn_blend_alpha: float = 0.0
    # Modification 2: adapt on 1 batch in every k and run inference only in between (1 = every batch).
    adapt_every: int = 1
    # Head fix: BatchNorm layers that see one value per image (BatchNorm after pooling, LeViT's two
    # heads) keep their training statistics and are not trained. Required for batch 1 and 2 on LeViT.
    freeze_pooled_bn: bool = True
    # Optional (plan 8A, Option B), which layers to adapt: train only normalization layers under these
    # module-name prefixes (None = all), and never those under frozen_prefixes (e.g. the final norm).
    trainable_prefixes: tuple[str, ...] | None = None
    frozen_prefixes: tuple[str, ...] = ()
    # Optional (plan 8A, Option B), stage swap: BatchNorm layers under these prefixes keep training
    # statistics whatever bn_stats says (run with adapt.method=norm, one stage at a time).
    bn_source_prefixes: tuple[str, ...] = ()
    # Confidence-shortcut log: record the mean |scale| of this normalization layer after every batch
    # (e.g. EdgeNeXt's "head.norm", the LayerNorm right before the classifier).
    track_norm: str | None = None
    # Scale lr by batch_size / reference_batch_size (used by the batch-size sweep).
    lr_scale_batch: bool = False
    reference_batch_size: int = 64
    save_predictions: bool = True
    warmup_batches: int = 10
    # ``profile`` command: timed batches after the warm-up.
    profile_batches: int = 50

    def validate(self) -> None:
        if self.bn_stats not in BN_STATS_MODES:
            raise ValueError(f"bn_stats must be one of {BN_STATS_MODES}")
        if not 0.0 <= self.bn_blend_alpha <= 1.0:
            raise ValueError("bn_blend_alpha must be in [0, 1]")
        if self.bn_stats != "blend" and self.bn_blend_alpha != 0.0:
            raise ValueError("bn_blend_alpha only applies with bn_stats=blend")
        if self.adapt_every < 1:
            raise ValueError("adapt_every must be at least 1")
        if self.trainable_prefixes is not None and len(self.trainable_prefixes) == 0:
            raise ValueError("trainable_prefixes must be non-empty or None")
        if self.reference_batch_size < 1 or self.warmup_batches < 0:
            raise ValueError("reference_batch_size must be positive and warmup_batches non-negative")
        if self.profile_batches < 1:
            raise ValueError("profile_batches must be positive")


def variant_label(config: Config, exp: ExperimentConfig) -> str:
    """Short description of the setting, e.g. ``full``, ``blend0.9+every5``, ``norm+src:stages.2``."""
    parts = []
    if config.adapt.method in ("norm", "tent"):
        if exp.bn_stats == "blend":
            parts.append(f"blend{exp.bn_blend_alpha:g}")
        elif exp.bn_stats != "batch":
            parts.append(f"bn-{exp.bn_stats}")
        if exp.bn_source_prefixes:
            parts.append("src:" + "+".join(exp.bn_source_prefixes))
        if not exp.freeze_pooled_bn:
            parts.append("pooledbn-batch")
    if config.adapt.method != "tent":
        return "+".join([config.adapt.method, *parts])
    if exp.trainable_prefixes:
        parts.append("only:" + "+".join(exp.trainable_prefixes))
    if exp.frozen_prefixes:
        parts.append("frozen:" + "+".join(exp.frozen_prefixes))
    if exp.adapt_every > 1:
        parts.append(f"every{exp.adapt_every}")
    return "+".join(parts) if parts else "full"


def scaled_lr(config: Config, exp: ExperimentConfig) -> float:
    """``adapt.lr``, scaled by batch_size / reference_batch_size when ``lr_scale_batch`` is set."""
    scale = config.data.batch_size / exp.reference_batch_size if exp.lr_scale_batch else 1.0
    return config.adapt.lr * scale


def batchnorm_plan(
    model: torch.nn.Module, spec: ModelSpec, config: Config, exp: ExperimentConfig
) -> BatchNormPlan | None:
    """The BatchNorm statistics plan for norm/tent, built on the still-pretrained model (None for source)."""
    if config.adapt.method not in ("norm", "tent"):
        return None
    side = spec.crop_size or spec.input_size or 224
    return plan_batchnorm(
        model,
        exp.bn_stats,
        alpha=exp.bn_blend_alpha,
        freeze_pooled=exp.freeze_pooled_bn,
        source_prefixes=exp.bn_source_prefixes,
        input_shape=(3, side, side),
    )


def build_runner(
    model: torch.nn.Module,
    spec: ModelSpec,
    config: Config,
    exp: ExperimentConfig,
    lr: float,
    *,
    on_phase: Any = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Wrap a device-placed pretrained model for this experiment (shared by ``run`` and ``profile``)."""
    selecting = exp.trainable_prefixes is not None or bool(exp.frozen_prefixes)
    runner, info = setup_adaptation(
        model,
        config,
        spec,
        lr=lr,
        select_params=select_params(exp.trainable_prefixes, exp.frozen_prefixes) if selecting else None,
        bn_plan=batchnorm_plan(model, spec, config, exp),
        on_phase=on_phase,
    )
    if exp.adapt_every > 1 and config.adapt.method == "tent":
        runner = IntermittentAdaptation(runner, exp.adapt_every)
    return runner, info


def _out_dir(config: Config, run_name: str) -> Path:
    out_dir = Path(config.runtime.output_dir) / run_name
    if out_dir.exists() and not config.runtime.overwrite:
        raise FileExistsError(f"output directory already exists: {out_dir} (set runtime.overwrite or pass --overwrite)")
    return out_dir


def _run_name(spec: ModelSpec, label: str, batch_size: int, suffix: str = "") -> str:
    return f"{spec.name}_{label}_bs{batch_size}{suffix}".replace(":", "-").replace("+", "_")


def run_experiment(config: Config, exp: ExperimentConfig, *, name: str | None = None) -> dict[str, Any]:
    config.validate()
    exp.validate()
    started = time.perf_counter()
    device = resolve_device(config.runtime.device)
    configure_determinism(config.runtime.deterministic)
    seed_everything(config.runtime.seed, device)
    model, spec = build_model(config.model)
    model = move_model(model, device)
    batch_size = config.data.batch_size
    lr = scaled_lr(config, exp)
    runner, info = build_runner(model, spec, config, exp, lr)
    label = variant_label(config, exp)
    run_name = name or exp.name or _run_name(spec, label, batch_size)
    out_dir = _out_dir(config, run_name)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    adapting = config.adapt.method == "tent"
    probe = norm_scale_probe(model, exp.track_norm) if exp.track_norm else None

    def observer_factory(dataset: Any) -> StreamRecorder:
        return StreamRecorder(
            device,
            dataset.indices,
            keep_predictions=exp.save_predictions,
            warmup_batches=exp.warmup_batches,
            probe=probe,
        )

    rows: list[dict[str, Any]] = []
    for item in run_schedule(runner, config, spec, device, observer_factory=observer_factory):
        recorder = item.observer
        predictions = recorder.predictions()
        if predictions is not None:
            np.savez_compressed(out_dir / "predictions" / f"{item.corruption}_s{item.severity}.npz", **predictions)
        rows.append(
            {
                "run": run_name,
                "model": spec.name,
                "method": config.adapt.method,
                "variant": label,
                "bn_stats": exp.bn_stats if config.adapt.method != "source" else "",
                "bn_blend_alpha": exp.bn_blend_alpha if exp.bn_stats == "blend" else "",
                "adapt_every": exp.adapt_every if adapting else "",
                "batch_size": batch_size,
                "lr": lr if adapting else 0.0,
                "corruption": item.corruption,
                "severity": item.severity,
                "examples": item.metrics.examples,
                "skip_examples": config.data.skip_examples,
                "error": item.metrics.error,
                "accuracy": item.metrics.accuracy,
                "entropy": item.metrics.entropy,
                "track_norm": exp.track_norm or "",
                **recorder.summary(),
                "trainable_params": info.get("adaptable_parameters", 0) if adapting else 0,
                "manifest": str(getattr(item.dataset, "manifest", "")),
            }
        )
    _write_outputs(out_dir, config, exp, rows, info, device, time.perf_counter() - started)
    return {"out_dir": out_dir, "rows": rows, "info": info}


def _timed(step: Any, inputs: Sequence[torch.Tensor]) -> list[float]:
    seconds = []
    for x in inputs:
        sync()
        started = time.perf_counter()
        step(x)
        sync()
        seconds.append(time.perf_counter() - started)
    return seconds


def _ms(values: Sequence[float]) -> tuple[float, float]:
    return (1000.0 * statistics.fmean(values), 1000.0 * statistics.median(values)) if values else (0.0, 0.0)


def _optimizer_of(runner: torch.nn.Module) -> torch.optim.Optimizer | None:
    for candidate in (runner, getattr(runner, "adapted", None)):
        optimizer = getattr(candidate, "optimizer", None)
        if isinstance(optimizer, torch.optim.Optimizer):
            return optimizer
    return None


def profile_experiment(config: Config, exp: ExperimentConfig, *, name: str | None = None) -> dict[str, Any]:
    """Experiment 4: cost of one setting on the first split.

    1. plain inference: a copy of the pretrained model, eval mode, no gradients (``plain_ms``);
    2. prediction latency: the forward pass as run during adaptation (``adaptive_prediction_ms``);
    3. the whole step including the update (``adapt_total_ms``), split into forward / loss / backward /
       step for the batches that update. With ``adapt_every > 1`` the total is the mean over all
       batches, updating or not, which is what sets throughput.
    Memory: parameters, trainable parameters, optimizer state, and activations (peak above the memory
    already held when the timed batches start). Timing excludes data loading (batches are preloaded on
    the device), synchronizes the device around every step, skips ``warmup_batches`` and reports the
    mean and the median.
    """
    config.validate()
    exp.validate()
    device = resolve_device(config.runtime.device)
    configure_determinism(config.runtime.deterministic)
    seed_everything(config.runtime.seed, device)
    model, spec = build_model(config.model)
    model = move_model(model, device)
    plain = copy.deepcopy(model).eval()
    timer = PhaseTimer()
    lr = scaled_lr(config, exp)
    runner, info = build_runner(model, spec, config, exp, lr, on_phase=timer)
    label = variant_label(config, exp)
    run_name = name or exp.name or _run_name(spec, label, config.data.batch_size, "_profile")
    out_dir = _out_dir(config, run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    corruption, severity = config.data.corruptions[0], config.data.severities[0]
    loader = split_loader(split_dataset(config, spec, corruption, severity), config, device)
    warm, timed_n = exp.warmup_batches, exp.profile_batches
    batches: list[torch.Tensor] = []
    for inputs, _targets in loader:
        batches.append(inputs.to(device))
        if len(batches) >= warm + timed_n:
            break
    if len(batches) <= warm:
        raise ValueError(f"need more than warmup_batches={warm} batches; the split gave {len(batches)}")
    warm_batches, timed_batches = batches[:warm], batches[warm:]

    with torch.inference_mode():
        for x in warm_batches:
            plain(x)
        reset_peak_memory(device)
        plain_base = allocated_memory_mb(device)
        plain_seconds = _timed(plain, timed_batches)
        plain_peak = peak_memory_mb(device)

    adapting = config.adapt.method == "tent"
    reset_fn = getattr(runner, "reset", None)
    if callable(reset_fn):
        reset_fn()
    context = torch.enable_grad() if adapting else torch.inference_mode()
    with context:
        for x in warm_batches:
            extract_logits(runner(x), spec.logits_fn)
        timer.reset()
        reset_peak_memory(device)
        adapt_base = allocated_memory_mb(device)
        adapt_seconds = _timed(runner, timed_batches)
        adapt_peak = peak_memory_mb(device)
        phases = timer.summary()

    plain_mean, plain_median = _ms(plain_seconds)
    adapt_mean, adapt_median = _ms(adapt_seconds)
    adapt_p95 = 1000.0 * sorted(adapt_seconds)[max(0, math.ceil(0.95 * len(adapt_seconds)) - 1)]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    row: dict[str, Any] = {
        "run": run_name,
        "model": spec.name,
        "method": config.adapt.method,
        "variant": label,
        "bn_stats": exp.bn_stats,
        "bn_blend_alpha": exp.bn_blend_alpha,
        "adapt_every": exp.adapt_every if adapting else 1,
        "batch_size": config.data.batch_size,
        "corruption": corruption,
        "severity": severity,
        "timed_batches": len(timed_batches),
        "plain_ms": plain_mean,
        "plain_median_ms": plain_median,
        "adapt_total_ms": adapt_mean,
        "adapt_median_ms": adapt_median,
        "adapt_p95_ms": adapt_p95,
        "adaptive_prediction_ms": phases["forward_ms"] if adapting else adapt_mean,
        **({key: value for key, value in phases.items() if key != "timed_batches"} if adapting else {}),
        "images_per_s_plain": config.data.batch_size / (plain_mean / 1000.0) if plain_mean else 0.0,
        "images_per_s_adapt": config.data.batch_size / (adapt_mean / 1000.0) if adapt_mean else 0.0,
        "param_mb": tensors_mb(model.parameters()),
        "trainable_param_mb": tensors_mb(trainable) if adapting else 0.0,
        "optimizer_state_mb": optimizer_state_mb(_optimizer_of(runner)),
        "plain_peak_mb": plain_peak,
        "plain_activation_mb": max(0.0, plain_peak - plain_base),
        "adapt_peak_mb": adapt_peak,
        "adapt_activation_mb": max(0.0, adapt_peak - adapt_base),
    }
    exp_dict = _jsonable(asdict(exp))
    (out_dir / "config.yaml").write_text(dump_yaml(config) + yaml.safe_dump({"experiment": exp_dict}), encoding="utf-8")
    with (out_dir / "profile.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    summary = {
        "device": device_info(device),
        "adaptation": {key: value for key, value in info.items() if key != "parameters"},
        "experiment": exp_dict,
        "config": config.to_dict(),
        "profile": row,
    }
    (out_dir / "profile.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return {"out_dir": out_dir, "row": row, "info": info}


def _write_outputs(
    out_dir: Path,
    config: Config,
    exp: ExperimentConfig,
    rows: list[dict[str, Any]],
    info: dict[str, Any],
    device: torch.device,
    elapsed: float,
) -> None:
    exp_dict = _jsonable(asdict(exp))
    (out_dir / "config.yaml").write_text(dump_yaml(config) + yaml.safe_dump({"experiment": exp_dict}), encoding="utf-8")
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "mean_error": statistics.fmean(row["error"] for row in rows) if rows else None,
        "elapsed_seconds": elapsed,
        "device": device_info(device),
        "adaptation": {key: value for key, value in info.items() if key != "parameters"},
        "experiment": exp_dict,
        "config": config.to_dict(),
        "rows": rows,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cursor = data
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value


TUPLE_FIELDS = ("trainable_prefixes", "frozen_prefixes", "bn_source_prefixes")
_EXPONENT_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")


def parse_override_value(raw: str) -> Any:
    """YAML value of a ``--set`` override. YAML 1.1 reads ``1e-5`` (no decimal point) as a string;
    read it as a float instead, so ``--set adapt.lr=1e-5`` works."""
    text = raw.strip()
    if _EXPONENT_NUMBER.fullmatch(text):
        return float(text)
    return yaml.safe_load(raw)


def load_experiment(path: str | Path, overrides: Sequence[str] = ()) -> tuple[Config, ExperimentConfig]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, separator, raw = item.partition("=")
        if not separator or not key:
            raise ValueError(f"override must look like key=value, got {item!r}")
        set_dotted(data, key.strip(), parse_override_value(raw))
    raw_exp = data.pop("experiment", None) or {}
    unknown = set(raw_exp) - set(ExperimentConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown experiment fields: {sorted(unknown)}")
    for key in TUPLE_FIELDS:
        if raw_exp.get(key) is not None:
            raw_exp[key] = tuple(raw_exp[key])
    return config_from_dict(data), ExperimentConfig(**raw_exp)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tnt_pytorch.experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("run", "accuracy run (experiments 1, 2, 3, 5, 6)"),
        ("profile", "cost profile of one setting (experiment 4)"),
        ("bnstats", "per-layer BatchNorm statistics, forward only (experiment 7)"),
    ):
        command_parser = sub.add_parser(command, help=help_text)
        command_parser.add_argument("--config", type=Path, required=True)
        command_parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
        command_parser.add_argument("--name")
        command_parser.add_argument("--overwrite", action="store_true")
        if command == "bnstats":
            command_parser.add_argument("--batch-sizes", default="1,4,16,64", help="group sizes to compare")
    args = parser.parse_args(argv)
    overrides = list(args.overrides)
    if args.overwrite:
        overrides.append("runtime.overwrite=true")
    config, exp = load_experiment(args.config, overrides)
    if args.command == "bnstats":
        from tnt_pytorch.bn_analysis import run_bn_analysis

        out_dir = _out_dir(config, args.name or exp.name or f"{config.model.name}_bnstats".replace(".", "-"))
        sizes = [int(item) for item in args.batch_sizes.split(",") if item.strip()]
        rows = run_bn_analysis(config, out_dir, sizes)
        print(f"{len(rows)} layer rows -> {out_dir / 'bn_stats.csv'}")
        return 0
    if args.command == "profile":
        profiled = profile_experiment(config, exp, name=args.name)
        row = profiled["row"]
        for key in (
            "plain_ms",
            "adaptive_prediction_ms",
            "adapt_total_ms",
            "adapt_p95_ms",
            "forward_ms",
            "backward_ms",
            "step_ms",
            "images_per_s_adapt",
            "adapt_activation_mb",
            "optimizer_state_mb",
        ):
            if key in row:
                print(f"{key:<24}{row[key]:>12.3f}")
        print(f"-> {profiled['out_dir']}")
        return 0
    result = run_experiment(config, exp, name=args.name)
    rows = result["rows"]
    print(f"{'corruption':<12}{'sev':>4}{'error':>9}{'collapse':>10}{'ms/batch':>10}{'peakMB':>9}")
    for row in rows:
        print(
            f"{row['corruption']:<12}{row['severity']:>4}{row['error']:>9.4f}{row['collapse_rate']:>10.3f}"
            f"{row['mean_batch_ms']:>10.1f}{row['peak_memory_mb']:>9.0f}"
        )
    print(f"mean error {statistics.fmean(r['error'] for r in rows):.4f} -> {result['out_dir']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
