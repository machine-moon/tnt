"""Experiment runner: one config in, cost / predictions / layer-change / continual results out.

Everything here is orchestration over shared pieces: ``setup_adaptation`` builds the model (with the
variant hooks), ``run_schedule`` walks the splits, ``evaluate`` does the batch loop with a
``StreamRecorder`` observing it. Run it with::

    python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml \
        --set adapt.method=tent --set data.batch_size=64 --name levit_tent
    python -m tnt_pytorch.experiments profile --config cfgs/levit_weather.yaml \
        --set data.batch_size=1 --name levit_profile_bs1

The YAML is the normal ``Config`` plus an optional top-level ``experiment:`` block (see
``ExperimentConfig``). ``--set a.b=value`` overrides any key; values are parsed as YAML.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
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
from tnt_pytorch.measure import (
    PhaseTimer,
    StreamRecorder,
    count_operations,
    layer_change_rows,
    optimizer_state_mb,
    tensors_mb,
)
from tnt_pytorch.models import ModelSpec, build_model
from tnt_pytorch.tent import extract_logits, parameter_summary
from tnt_pytorch.tent_variants import ComeObjective, EntropyFilter, IntermittentAdaptation, select_by_prefix

METRIC_FIELDS = (
    "run",
    "model",
    "method",
    "variant",
    "batch_size",
    "lr",
    "loop",
    "corruption",
    "severity",
    "examples",
    "error",
    "accuracy",
    "entropy",
    "batches",
    "mean_batch_ms",
    "median_batch_ms",
    "images_per_s",
    "peak_memory_mb",
    "baseline_memory_mb",
    "fraction_used",
    "batches_skipped",
    "trainable_params",
    "manifest",
)


@dataclass
class ExperimentConfig:
    """Options on top of ``Config`` for the cost / variant / continual experiments."""

    name: str | None = None
    # Entropy filter: only samples with entropy < entropy_fraction * ln(num_classes) enter the loss
    # (EATA uses 0.4). A batch where no sample passes skips backward and the optimizer step.
    entropy_fraction: float | None = None
    # Last-k layers: only normalization layers whose module name equals or sits under one of these
    # prefixes are trained, e.g. ["layer4"] or ["blocks.10", "blocks.11", "norm"]. Every other
    # normalization layer keeps using batch statistics but is not updated.
    trainable_prefixes: tuple[str, ...] | None = None
    # Adaptation loss: "entropy" is TENT; "come" is COME (Zhang et al., ICLR 2025), which replaces the loss only.
    objective: str = "entropy"
    come_tau: float = 1.0
    # Adapt only on every N-th batch and run plain inference in between (1 = adapt on every batch).
    adapt_every: int = 1
    # Scale lr by batch_size / reference_batch_size (used by the batch-size sweep).
    lr_scale_batch: bool = False
    reference_batch_size: int = 64
    # Where BatchNorm statistics come from during norm/tent (see ``bn_stats``): "batch" (TENT default),
    # "source" (training statistics) or "ema" (running average over the stream, from the training stats).
    bn_stats: str = "batch"
    bn_ema_momentum: float = 0.1
    # Keep BatchNorm layers that see one value per image (BatchNorm after pooling) on training statistics.
    freeze_pooled_bn: bool = True
    # Continual adaptation: reset once at the start, then run ``loops`` passes over the schedule.
    continual: bool = False
    loops: int = 1
    save_predictions: bool = True
    save_layer_change: bool = True
    # Save the adapted normalization state after each split (tent only; used by analysis/gradcam.py).
    save_adapted_state: bool = True
    warmup_batches: int = 10
    # ``profile`` command: timed batches after the warm-up, and batches traced for operator counts.
    profile_batches: int = 50
    profile_trace_batches: int = 5

    def validate(self) -> None:
        if self.entropy_fraction is not None and self.entropy_fraction <= 0:
            raise ValueError("entropy_fraction must be positive or None")
        if self.trainable_prefixes is not None and len(self.trainable_prefixes) == 0:
            raise ValueError("trainable_prefixes must be non-empty or None")
        if self.objective not in ("entropy", "come"):
            raise ValueError("objective must be 'entropy' or 'come'")
        if self.objective == "come" and self.entropy_fraction is not None:
            raise ValueError("entropy_fraction filters the entropy loss and cannot be combined with objective=come")
        if self.adapt_every < 1:
            raise ValueError("adapt_every must be at least 1")
        if self.loops < 1:
            raise ValueError("loops must be positive")
        if self.loops > 1 and not self.continual:
            raise ValueError("loops > 1 only makes sense with continual: true (episodic runs reset every item)")
        if self.reference_batch_size < 1 or self.warmup_batches < 0:
            raise ValueError("reference_batch_size must be positive and warmup_batches non-negative")
        if self.bn_stats not in BN_STATS_MODES:
            raise ValueError(f"bn_stats must be one of {BN_STATS_MODES}")
        if not 0.0 < self.bn_ema_momentum <= 1.0:
            raise ValueError("bn_ema_momentum must be in (0, 1]")
        if self.profile_batches < 1 or self.profile_trace_batches < 0:
            raise ValueError("profile_batches must be positive and profile_trace_batches non-negative")


def variant_label(config: Config, exp: ExperimentConfig) -> str:
    bn_parts = []
    if config.adapt.method in ("norm", "tent"):
        if exp.bn_stats != "batch":
            bn_parts.append(f"bn-{exp.bn_stats}")
        if not exp.freeze_pooled_bn:
            bn_parts.append("pooledbn-batch")
    if config.adapt.method != "tent":
        return "+".join([config.adapt.method, *bn_parts])
    parts = list(bn_parts)
    if exp.objective != "entropy":
        parts.append(exp.objective)
    if exp.entropy_fraction is not None:
        parts.append(f"filter{exp.entropy_fraction:g}")
    if exp.trainable_prefixes:
        parts.append("last:" + "+".join(exp.trainable_prefixes))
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
        momentum=exp.bn_ema_momentum,
        freeze_pooled=exp.freeze_pooled_bn,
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
) -> tuple[torch.nn.Module, dict[str, Any], EntropyFilter | None]:
    """Wrap a device-placed pretrained model for this experiment (shared by ``run`` and ``profile``)."""
    entropy_filter = None
    if exp.entropy_fraction is not None:
        entropy_filter = EntropyFilter(exp.entropy_fraction * math.log(spec.num_classes or 1000))
    runner, info = setup_adaptation(
        model,
        config,
        spec,
        lr=lr,
        select_params=select_by_prefix(exp.trainable_prefixes) if exp.trainable_prefixes else None,
        reduce=entropy_filter,
        objective=ComeObjective(exp.come_tau) if exp.objective == "come" else None,
        bn_plan=batchnorm_plan(model, spec, config, exp),
        on_phase=on_phase,
    )
    if exp.adapt_every > 1 and config.adapt.method == "tent":
        runner = IntermittentAdaptation(runner, exp.adapt_every)
    return runner, info, entropy_filter


def norm_module_state(model: torch.nn.Module, norm_modules: Sequence[str]) -> dict[str, torch.Tensor]:
    """State-dict entries (affine parameters and statistics) of the normalization layers only."""
    prefixes = tuple(f"{name}." for name in norm_modules)
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if key.startswith(prefixes) and isinstance(value, torch.Tensor)
    }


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
    runner, info, entropy_filter = build_runner(model, spec, config, exp, lr)
    label = variant_label(config, exp)
    run_name = name or exp.name or f"{spec.name}_{label}_bs{batch_size}".replace(":", "-").replace("+", "_")
    out_dir = Path(config.runtime.output_dir) / run_name
    if out_dir.exists() and not config.runtime.overwrite:
        raise FileExistsError(f"output directory already exists: {out_dir} (set runtime.overwrite or pass --overwrite)")
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)

    names: list[str] = list(info.get("parameters", []))
    by_name = dict(model.named_parameters())
    params = [by_name[item] for item in names]
    before = [parameter.detach().clone() for parameter in params]  # source weights: nothing has adapted yet
    norm_modules = parameter_summary(model)["norm_modules"]
    adapting = config.adapt.method == "tent"

    def observer_factory(dataset: Any) -> StreamRecorder:
        return StreamRecorder(
            device, dataset.indices, keep_predictions=exp.save_predictions, warmup_batches=exp.warmup_batches
        )

    rows: list[dict[str, Any]] = []
    change_rows: list[dict[str, Any]] = []
    for item in run_schedule(
        runner, config, spec, device, loops=exp.loops, continual=exp.continual, observer_factory=observer_factory
    ):
        recorder = item.observer
        predictions = recorder.predictions()
        if predictions is not None:
            file = out_dir / "predictions" / f"{item.corruption}_s{item.severity}_loop{item.loop}.npz"
            np.savez_compressed(file, **predictions)
        if exp.save_adapted_state and adapting:
            state_dir = out_dir / "adapted_state"
            state_dir.mkdir(exist_ok=True)
            norm_state = norm_module_state(model, norm_modules)
            torch.save(norm_state, state_dir / f"{item.corruption}_s{item.severity}_loop{item.loop}.pt")
        if exp.save_layer_change and params:
            change_rows += layer_change_rows(
                names,
                params,
                before,
                norm_modules,
                loop=item.loop,
                corruption=item.corruption,
                severity=item.severity,
            )
        used, skipped = (entropy_filter.fraction_used, entropy_filter.batches_skipped) if entropy_filter else (1.0, 0)
        if entropy_filter:
            entropy_filter.reset_counters()
        rows.append(
            {
                "run": run_name,
                "model": spec.name,
                "method": config.adapt.method,
                "variant": label,
                "batch_size": batch_size,
                "lr": lr if adapting else 0.0,
                "loop": item.loop,
                "corruption": item.corruption,
                "severity": item.severity,
                "examples": item.metrics.examples,
                "error": item.metrics.error,
                "accuracy": item.metrics.accuracy,
                "entropy": item.metrics.entropy,
                **recorder.summary(),
                "fraction_used": used,
                "batches_skipped": skipped,
                "trainable_params": info.get("adaptable_parameters", 0) if adapting else 0,
                "manifest": str(getattr(item.dataset, "manifest", "")),
            }
        )
    _write_outputs(out_dir, config, exp, rows, change_rows, info, device, time.perf_counter() - started)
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
    """Cost profile of one setting on the first split (I6): three timings, phase split, memory split.

    1. plain inference: a copy of the pretrained model, eval mode, no gradients;
    2. adaptive prediction: the forward pass as run during adaptation (gradient recording, BatchNorm
       statistics per ``bn_stats``) — the ``forward_ms`` phase;
    3. prediction + update: the whole adaptation step (``adapt_total_ms``), split into forward / loss /
       backward / step.
    Memory: parameters, trainable parameters, optimizer state, and activations (peak above the memory
    already held when the timed batches start). Operator and GPU-kernel counts come from a short
    ``torch.profiler`` trace. Timing excludes data loading (batches are preloaded on the device).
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
    runner, info, _ = build_runner(model, spec, config, exp, lr, on_phase=timer)
    label = variant_label(config, exp)
    run_name = name or exp.name or f"{spec.name}_{label}_bs{config.data.batch_size}_profile".replace(":", "-")
    run_name = run_name.replace("+", "_")
    out_dir = Path(config.runtime.output_dir) / run_name
    if out_dir.exists() and not config.runtime.overwrite:
        raise FileExistsError(f"output directory already exists: {out_dir} (set runtime.overwrite or pass --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)

    corruption, severity = config.data.corruptions[0], config.data.severities[0]
    loader = split_loader(split_dataset(config, spec, corruption, severity), config, device)
    warm, timed_n, trace_n = exp.warmup_batches, exp.profile_batches, exp.profile_trace_batches
    batches: list[torch.Tensor] = []
    for inputs, _targets in loader:
        batches.append(inputs.to(device))
        if len(batches) >= warm + timed_n:
            break
    if len(batches) <= warm:
        raise ValueError(f"need more than warmup_batches={warm} batches; the split gave {len(batches)}")
    warm_batches, timed_batches = batches[:warm], batches[warm:]
    trace_batches = timed_batches[: max(1, trace_n)]

    with torch.inference_mode():
        for x in warm_batches:
            plain(x)
        reset_peak_memory(device)
        plain_base = allocated_memory_mb(device)
        plain_seconds = _timed(plain, timed_batches)
        plain_peak = peak_memory_mb(device)
        trace_iter = iter(trace_batches * max(1, trace_n))
        plain_ops = count_operations(lambda: plain(next(trace_iter)), device, trace_n) if trace_n else {}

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
        timer.enabled = False
        trace_iter = iter(trace_batches * max(1, trace_n))
        adapt_ops = count_operations(lambda: runner(next(trace_iter)), device, trace_n) if trace_n else {}

    plain_mean, plain_median = _ms(plain_seconds)
    adapt_mean, adapt_median = _ms(adapt_seconds)
    adapt_p95 = 1000.0 * sorted(adapt_seconds)[max(0, math.ceil(0.95 * len(adapt_seconds)) - 1)]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    row: dict[str, Any] = {
        "run": run_name,
        "model": spec.name,
        "method": config.adapt.method,
        "variant": label,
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
        **{f"plain_{key}": value for key, value in plain_ops.items()},
        **{f"adapt_{key}": value for key, value in adapt_ops.items()},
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
    change_rows: list[dict[str, Any]],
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
    if change_rows:
        with (out_dir / "layer_change.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(change_rows[0]))
            writer.writeheader()
            writer.writerows(change_rows)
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


def load_experiment(path: str | Path, overrides: Sequence[str] = ()) -> tuple[Config, ExperimentConfig]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, separator, raw = item.partition("=")
        if not separator or not key:
            raise ValueError(f"override must look like key=value, got {item!r}")
        set_dotted(data, key.strip(), yaml.safe_load(raw))
    raw_exp = data.pop("experiment", None) or {}
    unknown = set(raw_exp) - set(ExperimentConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown experiment fields: {sorted(unknown)}")
    if raw_exp.get("trainable_prefixes") is not None:
        raw_exp["trainable_prefixes"] = tuple(raw_exp["trainable_prefixes"])
    return config_from_dict(data), ExperimentConfig(**raw_exp)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tnt_pytorch.experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (("run", "run one experiment"), ("profile", "cost profile of one setting (I6)")):
        command_parser = sub.add_parser(command, help=help_text)
        command_parser.add_argument("--config", type=Path, required=True)
        command_parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
        command_parser.add_argument("--name")
        command_parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    overrides = list(args.overrides)
    if args.overwrite:
        overrides.append("runtime.overwrite=true")
    config, exp = load_experiment(args.config, overrides)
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
            "adapt_activation_mb",
            "optimizer_state_mb",
            "adapt_gpu_kernels",
        ):
            if key in row:
                print(f"{key:<24}{row[key]:>12.3f}")
        print(f"-> {profiled['out_dir']}")
        return 0
    result = run_experiment(config, exp, name=args.name)
    rows = result["rows"]
    print(f"{'corruption':<12}{'sev':>4}{'loop':>5}{'error':>9}{'ms/batch':>10}{'peakMB':>9}{'used':>7}")
    for row in rows:
        print(
            f"{row['corruption']:<12}{row['severity']:>4}{row['loop']:>5}{row['error']:>9.4f}"
            f"{row['mean_batch_ms']:>10.1f}{row['peak_memory_mb']:>9.0f}{row['fraction_used']:>7.2f}"
        )
    print(f"mean error {statistics.fmean(r['error'] for r in rows):.4f} -> {result['out_dir']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
