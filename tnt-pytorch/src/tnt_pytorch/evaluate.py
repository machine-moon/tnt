"""Evaluation loop, ImageNet-C splits, and the without-TENT / with-TENT setup."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import nn

from tnt_pytorch.config import Config, resolve_normalize
from tnt_pytorch.data import build_dataset, make_loader
from tnt_pytorch.device import autocast, sync
from tnt_pytorch.models import ModelSpec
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


class BatchObserver(Protocol):
    """Optional hook for ``evaluate``: sees every batch right after its model step finished."""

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
    """Run one pass over ``loader``; with ``adapting`` gradients stay enabled so Tent can update.

    The logits are the ones used for the prediction: for Tent they come from the forward pass before
    that batch's update (``forward_and_adapt`` returns the pre-update output). With an ``observer``, the
    device is synchronized after each model step (forward, plus backward and update when adapting), so
    ``observer.batch`` runs once that batch is fully finished. ``on_batch_metrics`` receives the image
    offset, the batch totals, and the UNIX time after evaluation and any adaptation update.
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
            logits = logits.detach().float()
            loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
            entropy = softmax_entropy(logits, dim=1).sum()
            batch_metrics = EvalMetrics(
                int(targets.numel()),
                int((logits.argmax(dim=1) == targets).sum().item()),
                float(loss.item()),
                float(entropy.item()),
            )
            if on_batch_metrics is not None:
                on_batch_metrics(total_examples, batch_metrics, time.time())
            total_correct += batch_metrics.correct
            total_examples += batch_metrics.examples
            loss_sum += batch_metrics.loss_sum
            entropy_sum += batch_metrics.entropy_sum
            if observer is not None:
                observer.batch(inputs, targets, logits, seconds)
    if observer is not None:
        observer.end()
    if total_examples == 0:
        raise ValueError(
            "no batches were evaluated: the split is smaller than the batch size with drop_last=true "
            "(lower data.batch_size, raise data.num_examples, or set data.drop_last=false)"
        )
    return EvalMetrics(total_examples, total_correct, loss_sum, entropy_sum)


def resolve_preprocessing(
    config: Config, spec: ModelSpec
) -> tuple[str | None, tuple[float, ...] | None, tuple[float, ...] | None]:
    """Normalization preset, mean, and std for this config and model (spec statistics unless overridden)."""
    normalize = resolve_normalize(config, spec)
    use_spec_stats = config.data.normalize is None and config.model.normalize is None
    return normalize, (spec.mean if use_spec_stats else None), (spec.std if use_spec_stats else None)


def split_dataset(config: Config, spec: ModelSpec, corruption: str, severity: int, preprocessing: Any = None) -> Any:
    """Build one seeded, preprocessed ImageNet-C split (the order is fixed by ``runtime.seed``)."""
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


def setup_adaptation(model: nn.Module, config: Config, spec: ModelSpec) -> tuple[nn.Module, dict[str, Any]]:
    """Wrap a device-placed pretrained model for ``source`` (without TENT) or ``tent`` (with TENT).

    ``source`` is the pretrained model in eval mode, never updated. ``tent`` is TENT as published:
    BatchNorm uses the test batch statistics, and only the normalization layers' scale and shift are
    trained, by minimizing the mean prediction entropy of each batch.
    """
    if config.adapt.method == "source":
        model.eval()
        return model, {"method": "source"}
    model = configure_model(model)
    params, names = collect_params(model)
    check_model(model)
    optimizer = build_optimizer(params, config)
    tented = Tent(
        model,
        optimizer,
        steps=config.adapt.steps,
        episodic=config.adapt.episodic,
        logits_fn=spec.logits_fn,
    )
    return tented, {"method": "tent", **parameter_summary(model), "parameters": names}


def build_optimizer(params: list[nn.Parameter], config: Config) -> torch.optim.Optimizer:
    """Optimizer for the adapted parameters."""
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
    """Restore an adaptation wrapper to its starting state when supported."""
    reset_fn = getattr(model, "reset", None)
    if callable(reset_fn):
        reset_fn()


__all__ = [
    "BatchObserver",
    "EvalMetrics",
    "build_optimizer",
    "evaluate",
    "reset",
    "resolve_preprocessing",
    "setup_adaptation",
    "split_dataset",
    "split_loader",
]
