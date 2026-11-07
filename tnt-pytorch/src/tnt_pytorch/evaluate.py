"""Evaluation, ImageNet-C weather benchmark, and run artifacts."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tnt_pytorch.config import Config, dump_yaml, resolve_normalize
from tnt_pytorch.data import build_dataset, make_loader
from tnt_pytorch.device import (
    autocast,
    configure_determinism,
    device_info,
    move_model,
    resolve_device,
    seed_everything,
)
from tnt_pytorch.models import ModelSpec, build_model
from tnt_pytorch.norm import Norm
from tnt_pytorch.norm import parameter_summary as norm_parameter_summary
from tnt_pytorch.tent import (
    Tent,
    check_model,
    collect_params,
    configure_model,
    extract_logits,
    parameter_summary,
    softmax_entropy,
)


@dataclass(frozen=True)
class EvalMetrics:
    """Accuracy, loss, and entropy over one pass."""

    examples: int
    correct: int
    loss_sum: float
    entropy_sum: float

    @property
    def accuracy(self) -> float:
        return self.correct / self.examples if self.examples else 0.0

    @property
    def error(self) -> float:
        return 1.0 - self.accuracy

    @property
    def loss(self) -> float:
        return self.loss_sum / self.examples if self.examples else 0.0

    @property
    def entropy(self) -> float:
        return self.entropy_sum / self.examples if self.examples else 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "examples": self.examples,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "error": self.error,
            "loss": self.loss,
            "entropy": self.entropy,
        }


@dataclass(frozen=True)
class BenchmarkRow:
    """Metrics for one ImageNet-C weather combination."""

    corruption: str
    severity: int
    epochs: int
    manifest: str
    metrics: EvalMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "corruption": self.corruption,
            "severity": self.severity,
            "epochs": self.epochs,
            "manifest": self.manifest,
            **self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class BenchmarkResult:
    """Complete weather benchmark result."""

    config: dict[str, Any]
    model: dict[str, Any]
    device: dict[str, Any]
    normalize: str | None
    adaptation: dict[str, Any]
    rows: tuple[BenchmarkRow, ...] = field(default_factory=tuple)
    elapsed_seconds: float = 0.0

    @property
    def mean_error(self) -> float:
        return _mean([row.metrics.error for row in self.rows])

    @property
    def severity5_mean_error(self) -> float:
        return _mean([row.metrics.error for row in self.rows if row.severity == 5])

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "model": self.model,
            "device": self.device,
            "normalize": self.normalize,
            "adaptation": self.adaptation,
            "rows": [row.to_dict() for row in self.rows],
            "mean_error": self.mean_error,
            "severity5_mean_error": self.severity5_mean_error,
            "elapsed_seconds": self.elapsed_seconds,
        }


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    *,
    logits_fn: Any = None,
    max_batches: int | None = None,
    adapting: bool = False,
    amp: bool = False,
) -> EvalMetrics:
    """Evaluate a model, optionally leaving gradients enabled for Tent."""
    total_examples = 0
    total_correct = 0
    loss_sum = 0.0
    entropy_sum = 0.0
    context = torch.enable_grad() if adapting else torch.inference_mode()
    with context:
        for batch_index, (inputs, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            with autocast(device, amp):
                outputs = model(inputs)
                logits = extract_logits(outputs, logits_fn)
                loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
                entropy = softmax_entropy(logits, dim=1).sum()
            predictions = logits.detach().argmax(dim=1)
            total_correct += int((predictions == targets).sum().item())
            total_examples += int(targets.numel())
            loss_sum += float(loss.detach().item())
            entropy_sum += float(entropy.detach().item())
    return EvalMetrics(total_examples, total_correct, loss_sum, entropy_sum)


def run_benchmark(config: Config) -> BenchmarkResult:
    """Run source, norm, or tent over the ImageNet-C weather group."""
    config.validate()
    started = time.perf_counter()
    device = resolve_device(config.runtime.device)
    configure_determinism(config.runtime.deterministic)
    seed_everything(config.runtime.seed, device)
    model, spec = build_model(config.model)
    normalize = resolve_normalize(config, spec)
    use_spec_stats = config.data.normalize is None and config.model.normalize is None
    mean = spec.mean if use_spec_stats else None
    std = spec.std if use_spec_stats else None
    model = move_model(model, device)
    adapted, adaptation_info = setup_adaptation(model, config, spec)
    rows: list[BenchmarkRow] = []
    for severity in config.data.severities:
        for corruption in config.data.corruptions:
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
            reset(adapted)
            metrics = EvalMetrics(0, 0, 0.0, 0.0)
            for _ in range(config.adapt.epochs):
                metrics = evaluate(
                    adapted,
                    loader,
                    device,
                    logits_fn=spec.logits_fn,
                    max_batches=config.runtime.max_batches,
                    adapting=config.adapt.method == "tent",
                    amp=config.runtime.amp,
                )
            rows.append(
                BenchmarkRow(
                    corruption=corruption,
                    severity=severity,
                    epochs=config.adapt.epochs,
                    manifest=str(getattr(dataset, "manifest", "")),
                    metrics=metrics,
                )
            )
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
        adaptation=adaptation_info,
        rows=tuple(rows),
        elapsed_seconds=time.perf_counter() - started,
    )


def setup_adaptation(model: nn.Module, config: Config, spec: ModelSpec) -> tuple[nn.Module, dict[str, Any]]:
    """Configure source, norm, or tent on a device-placed model."""
    if config.adapt.method == "source":
        model.eval()
        return model, {"method": "source"}
    if config.adapt.method == "norm":
        normed = Norm(model, eps=config.adapt.bn_eps, momentum=config.adapt.bn_momentum)
        return normed, {
            "method": "norm",
            "bn_modules": norm_parameter_summary(normed.model)["batch_norm_modules"],
        }
    model = configure_model(model)
    params, names = collect_params(model)
    check_model(model)
    optimizer = _build_optimizer(params, config)
    tented = Tent(
        model,
        optimizer,
        steps=config.adapt.steps,
        episodic=config.adapt.episodic,
        logits_fn=spec.logits_fn,
    )
    return tented, {"method": "tent", **parameter_summary(model), "parameters": names}


def _build_optimizer(params: list[nn.Parameter], config: Config) -> torch.optim.Optimizer:
    if config.adapt.optimizer == "adam":
        return torch.optim.Adam(
            params,
            lr=config.adapt.lr,
            betas=(config.adapt.beta1, config.adapt.beta2),
            weight_decay=config.adapt.weight_decay,
        )
    return torch.optim.SGD(
        params,
        lr=config.adapt.lr,
        momentum=config.adapt.momentum,
        weight_decay=config.adapt.weight_decay,
    )


def reset(model: nn.Module) -> None:
    """Reset an adaptation wrapper when supported."""
    reset_fn = getattr(model, "reset", None)
    if callable(reset_fn):
        reset_fn()


def save_run(
    output_dir: str | Path,
    config: Config,
    result: BenchmarkResult,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write config, JSON, and CSV artifacts."""
    directory = Path(output_dir)
    if directory.exists() and not overwrite:
        raise FileExistsError(f"output directory already exists: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.yaml"
    results_path = directory / "results.json"
    metrics_path = directory / "metrics.csv"
    config_path.write_text(dump_yaml(config), encoding="utf-8")
    results_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "corruption",
                "severity",
                "epochs",
                "examples",
                "correct",
                "accuracy",
                "error",
                "loss",
                "entropy",
                "manifest",
            ],
        )
        writer.writeheader()
        for row in result.rows:
            writer.writerow(row.to_dict())
    return {"config": config_path, "results": results_path, "metrics": metrics_path}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


__all__ = [
    "BenchmarkResult",
    "BenchmarkRow",
    "EvalMetrics",
    "evaluate",
    "reset",
    "run_benchmark",
    "save_run",
    "setup_adaptation",
]
