"""Evaluation, ImageNet-C weather benchmark, and run artifacts."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import nn

from tnt_pytorch.bn_stats import BatchNormPlan, apply_batchnorm_plan
from tnt_pytorch.config import Config, dump_yaml, resolve_normalize
from tnt_pytorch.data import build_dataset, make_loader
from tnt_pytorch.device import (
    autocast,
    configure_determinism,
    device_info,
    move_model,
    resolve_device,
    seed_everything,
    sync,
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


class BatchObserver(Protocol):
    """Optional hook for ``evaluate``: sees every batch with the seconds its model step took."""

    def begin(self) -> None: ...

    def batch(self, inputs: torch.Tensor, targets: torch.Tensor, logits: torch.Tensor, seconds: float) -> None: ...

    def end(self) -> None: ...


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    *,
    logits_fn: Any = None,
    max_batches: int | None = None,
    adapting: bool = False,
    amp: bool = False,
    observer: BatchObserver | None = None,
    on_batch_metrics: Callable[[int, EvalMetrics, float], None] | None = None,
) -> EvalMetrics:
    """Evaluate a model, optionally leaving gradients enabled for Tent.

    With an ``observer``, each model step (forward, plus backward and update when adapting) is timed
    with the device synchronized around it and reported to the observer; metrics are unchanged.
    ``on_batch_metrics`` receives the image offset, batch totals, and UNIX finish time after evaluation
    and any adaptation update.
    """
    total_examples = 0
    total_correct = 0
    loss_sum = 0.0
    entropy_sum = 0.0
    context = torch.enable_grad() if adapting else torch.inference_mode()
    if observer is not None:
        observer.begin()
    with context:
        for batch_index, (inputs, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            if observer is not None:
                sync(device)
                started = time.perf_counter()
            with autocast(device, amp):
                outputs = model(inputs)
                logits = extract_logits(outputs, logits_fn)
            if observer is not None:
                sync(device)
                seconds = time.perf_counter() - started
            with autocast(device, amp):
                loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
                entropy = softmax_entropy(logits, dim=1).sum()
            predictions = logits.detach().argmax(dim=1)
            batch_metrics = EvalMetrics(
                targets.numel(),
                int((predictions == targets).sum().item()),
                float(loss.detach().item()),
                float(entropy.detach().item()),
            )
            if on_batch_metrics is not None:
                on_batch_metrics(total_examples, batch_metrics, time.time())
            total_correct += batch_metrics.correct
            total_examples += batch_metrics.examples
            loss_sum += batch_metrics.loss_sum
            entropy_sum += batch_metrics.entropy_sum
            if observer is not None:
                observer.batch(inputs, targets, logits.detach(), seconds)
    if observer is not None:
        observer.end()
    if total_examples == 0:
        raise ValueError(
            "no batches were evaluated: the split is smaller than the batch size with drop_last=true "
            "(lower data.batch_size, raise data.num_examples, or set data.drop_last=false)"
        )
    return EvalMetrics(total_examples, total_correct, loss_sum, entropy_sum)


@dataclass(frozen=True)
class ScheduleItem:
    """One finished pass over a corruption/severity split."""

    severity: int
    corruption: str
    dataset: Any
    metrics: EvalMetrics
    observer: Any = None


def resolve_preprocessing(
    config: Config, spec: ModelSpec
) -> tuple[str | None, tuple[float, ...] | None, tuple[float, ...] | None]:
    """Normalization preset, mean, and std for this config and model (spec statistics unless overridden)."""
    normalize = resolve_normalize(config, spec)
    use_spec_stats = config.data.normalize is None and config.model.normalize is None
    return normalize, (spec.mean if use_spec_stats else None), (spec.std if use_spec_stats else None)


def split_dataset(config: Config, spec: ModelSpec, corruption: str, severity: int, preprocessing: Any = None) -> Any:
    """Build one seeded, preprocessed ImageNet-C split."""
    normalize, mean, std = preprocessing or resolve_preprocessing(config, spec)
    return build_dataset(
        config.data.root,
        corruption=corruption,
        severity=severity,
        order=config.data.order,
        seed=config.runtime.seed,
        num_examples=config.data.num_examples,
        skip_examples=config.data.skip_examples,
        normalize=normalize,
        mean=mean,
        std=std,
        resize_size=spec.resize_size,
        crop_size=spec.crop_size,
    )


def split_loader(dataset: Any, config: Config, device: torch.device) -> torch.utils.data.DataLoader:
    return make_loader(
        dataset,
        batch_size=config.data.batch_size,
        device=device,
        num_workers=config.data.num_workers,
        drop_last=config.data.drop_last,
    )


def run_schedule(
    adapted: nn.Module,
    config: Config,
    spec: ModelSpec,
    device: torch.device,
    *,
    observer_factory: Callable[[Any], BatchObserver] | None = None,
) -> Iterator[ScheduleItem]:
    """Run every (severity, corruption) split, yielding after each so callers can inspect the model.

    The model is reset before every split, so each corruption starts from the pretrained weights.
    ``observer_factory(dataset)`` creates the per-split observer passed to ``evaluate``.
    """
    preprocessing = resolve_preprocessing(config, spec)
    for severity in config.data.severities:
        for corruption in config.data.corruptions:
            dataset = split_dataset(config, spec, corruption, severity, preprocessing)
            loader = split_loader(dataset, config, device)
            reset(adapted)
            observer = observer_factory(dataset) if observer_factory is not None else None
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
                    observer=observer,
                )
            yield ScheduleItem(severity, corruption, dataset, metrics, observer)


def run_benchmark(config: Config) -> BenchmarkResult:
    """Run source, norm, or tent over the ImageNet-C weather group."""
    config.validate()
    started = time.perf_counter()
    device = resolve_device(config.runtime.device)
    configure_determinism(config.runtime.deterministic)
    seed_everything(config.runtime.seed, device)
    model, spec = build_model(config.model)
    normalize = resolve_preprocessing(config, spec)[0]
    model = move_model(model, device)
    adapted, adaptation_info = setup_adaptation(model, config, spec)
    rows = [
        BenchmarkRow(
            corruption=item.corruption,
            severity=item.severity,
            epochs=config.adapt.epochs,
            manifest=str(getattr(item.dataset, "manifest", "")),
            metrics=item.metrics,
        )
        for item in run_schedule(adapted, config, spec, device)
    ]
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


def setup_adaptation(
    model: nn.Module,
    config: Config,
    spec: ModelSpec,
    *,
    lr: float | None = None,
    select_params: Callable[[nn.Module], tuple[list[nn.Parameter], list[str]]] | None = None,
    bn_plan: BatchNormPlan | None = None,
    on_phase: Callable[[str], None] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Configure source, norm, or tent on a device-placed model.

    Tent-only hooks: ``lr`` overrides ``config.adapt.lr``; ``select_params(model)`` returns the subset of
    normalization parameters to train (it must freeze the rest); ``on_phase`` is Tent's timing hook.
    ``bn_plan`` (norm and tent) lists the BatchNorm layers that keep their training statistics (the head
    fix, the optional stage swap); build it with ``plan_batchnorm`` on the pretrained model before calling
    this. BatchNorm layers kept on training statistics because they see one value per image (the head
    fix) are not trained either.
    """
    if config.adapt.method == "source":
        model.eval()
        return model, {"method": "source"}
    bn_info: dict[str, Any] = {}

    def prepare(configured: nn.Module) -> None:
        if bn_plan is not None:
            bn_info.update(apply_batchnorm_plan(configured, bn_plan))

    if config.adapt.method == "norm":
        normed = Norm(model, eps=config.adapt.bn_eps, momentum=config.adapt.bn_momentum, prepare=prepare)
        return normed, {
            "method": "norm",
            "bn_modules": norm_parameter_summary(normed.model)["batch_norm_modules"],
            **bn_info,
        }
    model = configure_model(model)
    prepare(model)
    params, names = collect_params(model)
    if select_params is not None:
        params, names = select_params(model)
    if bn_plan is not None and bn_plan.pooled:
        pooled = tuple(bn_plan.pooled)
        kept = [(p, n) for p, n in zip(params, names) if n.rsplit(".", 1)[0] not in pooled]
        for parameter, name in zip(params, names):
            if name.rsplit(".", 1)[0] in pooled:
                parameter.requires_grad_(False)
        params, names = [p for p, _ in kept], [n for _, n in kept]
        if not params:
            raise ValueError("no parameters left to adapt after freezing the pooled BatchNorm layers")
    check_model(model)
    optimizer = build_optimizer(params, config, lr)
    tented = Tent(
        model,
        optimizer,
        steps=config.adapt.steps,
        episodic=config.adapt.episodic,
        logits_fn=spec.logits_fn,
        on_phase=on_phase,
    )
    summary = parameter_summary(model)
    adaptable = sum(parameter.numel() for parameter in params)
    summary["adaptable_parameters"] = adaptable
    summary["fraction"] = (adaptable / summary["total_parameters"]) if summary["total_parameters"] else 0.0
    return tented, {"method": "tent", **summary, **bn_info, "parameters": names}


def build_optimizer(params: list[nn.Parameter], config: Config, lr: float | None = None) -> torch.optim.Optimizer:
    """Optimizer for the adapted parameters; ``lr`` overrides ``config.adapt.lr``."""
    lr = config.adapt.lr if lr is None else lr
    if config.adapt.optimizer == "adam":
        return torch.optim.Adam(
            params,
            lr=lr,
            betas=(config.adapt.beta1, config.adapt.beta2),
            weight_decay=config.adapt.weight_decay,
        )
    return torch.optim.SGD(
        params,
        lr=lr,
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
    "BatchObserver",
    "BenchmarkResult",
    "BenchmarkRow",
    "EvalMetrics",
    "ScheduleItem",
    "build_optimizer",
    "evaluate",
    "reset",
    "resolve_preprocessing",
    "run_benchmark",
    "run_schedule",
    "save_run",
    "setup_adaptation",
    "split_dataset",
    "split_loader",
]
