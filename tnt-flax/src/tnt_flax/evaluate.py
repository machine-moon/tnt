"""Evaluation, ImageNet-C weather benchmark, and run artifacts."""

from __future__ import annotations

import csv
import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from tnt_flax.config import Config, dump_yaml, resolve_normalize
from tnt_flax.data import ImageNetC, iterate_batches, make_batches
from tnt_flax.device import device_info, seed_everything
from tnt_flax.models import build_model
from tnt_flax.tent import (
    Norm,
    Tent,
    check_model,
    collect_params,
    configure_batch_norm,
    configure_model,
    parameter_summary,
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
    model: Any,
    batches,
    *,
    logits_fn: Any = None,
    max_batches: int | None = None,
) -> EvalMetrics:
    """Evaluate an NNX model or Tent/Norm wrapper over deterministic batches."""
    examples = jnp.array(0, dtype=jnp.int32)
    correct = jnp.array(0, dtype=jnp.int32)
    loss_sum = jnp.array(0.0, dtype=jnp.float32)
    entropy_sum = jnp.array(0.0, dtype=jnp.float32)
    for batch_index, (images, labels) in enumerate(batches):
        if max_batches is not None and batch_index >= max_batches:
            break
        inputs = jnp.asarray(images)
        targets = jnp.asarray(labels, dtype=jnp.int32)
        outputs = model(inputs)
        logits = outputs if logits_fn is None else logits_fn(outputs)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        selected = jnp.take_along_axis(log_probs, targets[:, None], axis=1).squeeze(1)
        loss_sum = loss_sum + (-selected).sum()
        entropy_sum = entropy_sum + _entropy(logits).sum()
        correct = correct + (jnp.argmax(logits, axis=-1) == targets).sum()
        examples = examples + targets.size
    host = jax.device_get((examples, correct, loss_sum, entropy_sum))
    return EvalMetrics(int(host[0]), int(host[1]), float(host[2]), float(host[3]))


def run_benchmark(config: Config) -> BenchmarkResult:
    """Run source, norm, or tent over ImageNet-C weather."""
    config.validate()
    started = time.perf_counter()
    seed_everything(config.runtime.seed)
    model, spec = build_model(config.model, seed=config.runtime.seed)
    normalize = resolve_normalize(config, spec)
    adapted, adaptation_info = setup_adaptation(model, config, spec.logits_fn)
    rows: list[BenchmarkRow] = []
    for severity in config.data.severities:
        for corruption in config.data.corruptions:
            reader = ImageNetC(
                config.data.root,
                corruption=corruption,
                severity=severity,
                order=config.data.order,
                seed=config.runtime.seed,
                num_examples=config.data.num_examples,
                normalize=normalize,
            )
            batches = make_batches(reader, batch_size=config.data.batch_size, drop_last=config.data.drop_last)
            reset(adapted)
            metrics = EvalMetrics(0, 0, 0.0, 0.0)
            for _ in range(config.adapt.epochs):
                metrics = evaluate(
                    adapted,
                    iterate_batches(batches, num_workers=config.data.num_workers),
                    logits_fn=None if config.adapt.method == "tent" else spec.logits_fn,
                    max_batches=config.runtime.max_batches,
                )
            rows.append(
                BenchmarkRow(
                    corruption=corruption,
                    severity=severity,
                    epochs=config.adapt.epochs,
                    manifest=reader.manifest,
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
        },
        device=dataclasses.asdict(device_info()),
        normalize=normalize,
        adaptation=adaptation_info,
        rows=tuple(rows),
        elapsed_seconds=time.perf_counter() - started,
    )


def setup_adaptation(model: nnx.Module, config: Config, logits_fn: Any) -> tuple[Any, dict[str, Any]]:
    """Configure source, norm, or tent on an NNX model."""
    if config.adapt.method == "source":
        configure_batch_norm(model, use_running_average=True)
        return model, {"method": "source"}
    if config.adapt.method == "norm":
        normed = Norm(model, eps=config.adapt.bn_eps, momentum=config.adapt.bn_momentum)
        return normed, {"method": "norm"}
    model = configure_model(model)
    trainable_filter, names = collect_params(model)
    check_model(model, trainable_filter)
    optimizer = nnx.Optimizer(model, _build_optimizer(config), wrt=trainable_filter)
    tented = Tent(
        model,
        optimizer,
        steps=config.adapt.steps,
        episodic=config.adapt.episodic,
        logits_fn=logits_fn,
    )
    return tented, {"method": "tent", **parameter_summary(model, trainable_filter), "parameters": list(names)}


def _build_optimizer(config: Config) -> optax.GradientTransformation:
    if config.adapt.optimizer == "adam":
        if config.adapt.weight_decay:
            return optax.adamw(
                config.adapt.lr,
                b1=config.adapt.beta1,
                b2=config.adapt.beta2,
                weight_decay=config.adapt.weight_decay,
            )
        return optax.adam(config.adapt.lr, b1=config.adapt.beta1, b2=config.adapt.beta2)
    sgd = optax.sgd(config.adapt.lr, momentum=config.adapt.momentum)
    if config.adapt.weight_decay:
        return optax.chain(optax.add_decayed_weights(config.adapt.weight_decay), sgd)
    return sgd


def reset(model: Any) -> None:
    """Reset an adaptation wrapper when supported."""
    reset_fn = getattr(model, "reset", None)
    if callable(reset_fn):
        reset_fn()


def save_run(
    output_dir: str | Path, config: Config, result: BenchmarkResult, *, overwrite: bool = False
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


def _entropy(logits):
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return -(jnp.exp(log_probs) * log_probs).sum(axis=-1)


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
