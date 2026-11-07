"""Single-pass evaluation loop and per-batch records."""

from __future__ import annotations

import time
from typing import Any, NotRequired, TypedDict, cast

import torch
from torch import nn

from tnt_pytorch.adaptation import extract_logits, softmax_entropy
from tnt_pytorch.device import autocast, synchronize
from tnt_pytorch.metrics import MetricAccumulator


class BatchRecord(TypedDict):
    """One batch's optimization and accuracy footprint."""

    batch: int
    epoch: int
    examples: int
    correct: int
    accuracy: float
    loss: float
    entropy: float
    seconds: float
    timestamp: int
    corruption: NotRequired[str]
    severity: NotRequired[int]


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    *,
    num_classes: int = 1000,
    logits_fn: Any = None,
    max_batches: int | None = None,
    adapting: bool = False,
    amp: bool = False,
    batch_records: list[BatchRecord] | None = None,
    cell: dict[str, Any] | None = None,
    epoch: int = 0,
) -> MetricAccumulator:
    """Evaluate a model and accumulate classification metrics."""
    metrics = MetricAccumulator(num_classes=num_classes)
    context = torch.enable_grad() if adapting else torch.inference_mode()

    with context:
        for batch_index, (inputs, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break

            inputs = inputs.to(device)
            targets = targets.to(device)
            started = time.perf_counter()
            logits, loss, entropy = _run_batch(
                model,
                inputs,
                targets,
                device,
                logits_fn=logits_fn,
                amp=amp,
            )
            metrics.update(logits, targets, loss, entropy)

            if batch_records is not None:
                record = _batch_record(batch_index, epoch, targets, logits, loss, entropy)
                # _batch_record's float conversions are the materialization point
                # for deferred backends (TorchTPU); seconds covers the full batch.
                record["seconds"] = time.perf_counter() - started
                record["timestamp"] = int(time.time())
                if cell:
                    record.update(cell)
                batch_records.append(cast(BatchRecord, record))

    return metrics


def _run_batch(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    *,
    logits_fn: Any,
    amp: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    synchronize(device)
    with autocast(device, amp):
        outputs = model(inputs)
        logits = extract_logits(outputs, logits_fn)
        loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
        entropy = softmax_entropy(logits, dim=1).sum()
    synchronize(device)
    return logits, loss, entropy


def _batch_record(
    batch: int,
    epoch: int,
    targets: torch.Tensor,
    logits: torch.Tensor,
    loss: torch.Tensor,
    entropy: torch.Tensor,
) -> dict[str, Any]:
    examples = int(targets.numel())
    correct = int((logits.detach().argmax(dim=1) == targets).sum())
    return {
        "batch": batch,
        "epoch": epoch,
        "examples": examples,
        "correct": correct,
        "accuracy": correct / examples if examples else 0.0,
        "loss": float(loss.detach()) / examples if examples else 0.0,
        "entropy": float(entropy.detach()) / examples if examples else 0.0,
    }


__all__ = ["BatchRecord", "evaluate"]
