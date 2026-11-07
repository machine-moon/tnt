"""Benchmark orchestration over ImageNet-C weather cells."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tnt_pytorch.config import Config, resolve_normalize
from tnt_pytorch.data import build_dataset, make_loader
from tnt_pytorch.device import (
    configure_determinism,
    device_info,
    move_model,
    resolve_device,
    seed_everything,
)
from tnt_pytorch.evaluation.adaptation import reset, setup_adaptation
from tnt_pytorch.evaluation.artifacts import (
    append_jsonl,
    read_completed_cells,
)
from tnt_pytorch.evaluation.engine import BatchRecord, evaluate
from tnt_pytorch.evaluation.types import BenchmarkResult, BenchmarkRow
from tnt_pytorch.metrics import MetricAccumulator
from tnt_pytorch.models import ModelSpec, build_model


def run_benchmark(
    config: Config,
    *,
    output_dir: str | Path | None = None,
    resume: bool = False,
) -> BenchmarkResult:
    """Run source, norm, or TENT over the ImageNet-C weather group."""
    config.validate()
    started = time.perf_counter()

    device = resolve_device(config.runtime.device)
    configure_determinism(config.runtime.deterministic)
    seed_everything(config.runtime.seed, device)

    model, spec = build_model(config.model)
    normalize = resolve_normalize(config, spec)
    mean, std = _normalization_stats(config, spec)
    model = move_model(model, device)
    adapted, adaptation_info = setup_adaptation(model, config, spec)

    directory = Path(output_dir) if output_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    metrics_journal = directory / "metrics.jsonl" if directory is not None else None
    batch_journal = directory / "batches.jsonl" if directory is not None else None
    completed = read_completed_cells(metrics_journal) if resume and metrics_journal is not None else set()

    rows: list[BenchmarkRow] = []
    for severity in config.data.severities:
        for corruption in config.data.corruptions:
            if (corruption, severity) in completed:
                continue

            row, batch_records = _run_cell(
                adapted,
                spec,
                config,
                device,
                corruption=corruption,
                severity=severity,
                normalize=normalize,
                mean=mean,
                std=std,
            )
            rows.append(row)
            if metrics_journal is not None:
                append_jsonl(metrics_journal, [row.to_dict()])
            if batch_journal is not None:
                append_jsonl(batch_journal, batch_records)
            _print_cell(row, started)

    return _build_result(config, spec, device, normalize, adaptation_info, rows, started)


def _run_cell(
    model: nn.Module,
    spec: ModelSpec,
    config: Config,
    device: torch.device,
    *,
    corruption: str,
    severity: int,
    normalize: str | None,
    mean: tuple[float, ...] | None,
    std: tuple[float, ...] | None,
) -> tuple[BenchmarkRow, list[BatchRecord]]:
    dataset = build_dataset(
        config.data.root,
        corruption=corruption,
        severity=severity,
        order=config.data.order,
        seed=config.runtime.seed,
        num_examples=config.data.num_examples,
        normalize=normalize,
        mean=mean,
        std=std,
        resize_size=spec.resize_size,
        crop_size=spec.crop_size,
    )
    loader = make_loader(
        dataset,
        batch_size=config.data.batch_size,
        device=device,
        num_workers=config.data.num_workers,
        drop_last=config.data.drop_last,
    )

    reset(model)
    metrics = MetricAccumulator(num_classes=spec.num_classes or 1000)
    batch_records: list[BatchRecord] = []
    for epoch in range(config.adapt.epochs):
        metrics = evaluate(
            model,
            loader,
            device,
            num_classes=spec.num_classes or 1000,
            logits_fn=spec.logits_fn,
            max_batches=config.runtime.max_batches,
            adapting=config.adapt.method == "tent",
            amp=config.runtime.amp,
            batch_records=batch_records,
            cell={"corruption": corruption, "severity": severity},
            epoch=epoch,
        )

    return (
        BenchmarkRow(
            corruption=corruption,
            severity=severity,
            epochs=config.adapt.epochs,
            manifest=str(getattr(dataset, "manifest", "")),
            metrics=metrics,
        ),
        batch_records,
    )


def _normalization_stats(config: Config, spec: ModelSpec) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    if config.data.normalize is not None or config.model.normalize is not None:
        return None, None
    return spec.mean, spec.std


def _build_result(
    config: Config,
    spec: ModelSpec,
    device: torch.device,
    normalize: str | None,
    adaptation: dict[str, Any],
    rows: list[BenchmarkRow],
    started: float,
) -> BenchmarkResult:
    return BenchmarkResult(
        config=config.to_dict(),
        model={
            "name": spec.name,
            "source": spec.source,
            "num_classes": spec.num_classes,
            "input_size": spec.input_size,
            "mean": spec.mean,
            "std": spec.std,
        },
        device=device_info(device),
        normalize=normalize,
        adaptation=adaptation,
        rows=tuple(rows),
        elapsed_seconds=time.perf_counter() - started,
    )


def _print_cell(row: BenchmarkRow, started: float) -> None:
    values = row.metrics.to_dict()
    print(
        f"[{row.corruption} {row.severity}] error={values['error']:.4f} "
        f"f1_w={values['f1_weighted']:.4f} elapsed={time.perf_counter() - started:.0f}s",
        flush=True,
    )


__all__ = ["run_benchmark"]
