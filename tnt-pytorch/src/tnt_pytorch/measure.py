"""Measurement helpers: a ``BatchObserver`` for cost and predictions, per-phase timing, memory
accounting, operator/kernel counts, and layer-wise parameter change."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from tnt_pytorch.device import sync
from tnt_pytorch.device.memory import allocated_memory_mb, peak_memory_mb, reset_peak_memory
from tnt_pytorch.tent import softmax_entropy


class StreamRecorder:
    """Plugs into ``evaluate(observer=...)``: step time, peak memory, and per-image predictions.

    ``dataset_indices[i]`` is the dataset index of the i-th image the loader yields (a sequential loader
    over an ``OrderedSubset``), which is what lets predictions line up across models and methods.
    """

    def __init__(
        self,
        device: torch.device,
        dataset_indices: np.ndarray,
        *,
        keep_predictions: bool = True,
        warmup_batches: int = 10,
    ) -> None:
        self.device = device
        self.dataset_indices = dataset_indices
        self.keep_predictions = keep_predictions
        self.warmup_batches = warmup_batches
        self._clear()

    def _clear(self) -> None:
        self.seconds: list[float] = []
        self.counts: list[int] = []
        self._kept: dict[str, list[np.ndarray]] = {
            "indices": [],
            "labels": [],
            "preds": [],
            "entropy": [],
            "confidence": [],
        }
        self._offset = 0
        self.peak_mb = 0.0
        self.baseline_mb = 0.0

    def begin(self) -> None:
        self._clear()
        reset_peak_memory(self.device)
        self.baseline_mb = allocated_memory_mb(self.device)

    def batch(self, inputs: Tensor, targets: Tensor, logits: Tensor, seconds: float) -> None:
        count = int(targets.numel())
        self.seconds.append(seconds)
        self.counts.append(count)
        if self.keep_predictions:
            with torch.no_grad():
                logits = logits.float()
                self._kept["indices"].append(self.dataset_indices[self._offset : self._offset + count])
                self._kept["labels"].append(targets.cpu().numpy())
                self._kept["preds"].append(logits.argmax(dim=1).cpu().numpy())
                self._kept["entropy"].append(softmax_entropy(logits, dim=1).cpu().numpy())
                self._kept["confidence"].append(logits.softmax(dim=1).max(dim=1).values.cpu().numpy())
        self._offset += count

    def end(self) -> None:
        self.peak_mb = peak_memory_mb(self.device)

    def summary(self) -> dict[str, float]:
        """Cost columns; the first ``warmup_batches`` steps are excluded when enough batches exist."""
        keep = slice(self.warmup_batches, None) if len(self.seconds) > self.warmup_batches else slice(None)
        timed, counts = self.seconds[keep], self.counts[keep]
        total = sum(timed)
        return {
            "batches": len(self.seconds),
            "mean_batch_ms": 1000.0 * statistics.fmean(timed) if timed else 0.0,
            "median_batch_ms": 1000.0 * statistics.median(timed) if timed else 0.0,
            "images_per_s": sum(counts) / total if total > 0 else 0.0,
            "peak_memory_mb": self.peak_mb,
            "baseline_memory_mb": self.baseline_mb,
        }

    def predictions(self) -> dict[str, np.ndarray] | None:
        if not self.keep_predictions or not self._kept["preds"]:
            return None
        return {key: np.concatenate(value) for key, value in self._kept.items()}


PHASES = ("forward", "loss", "backward", "step")
_MIB = 1024 * 1024


class PhaseTimer:
    """``on_phase`` hook for ``Tent``: wall time of each phase of every adaptation step.

    The device is synchronized at every mark, so each phase's time is the work actually done in it.
    Batches that skip the update record no "backward"/"step" (counted as 0 ms in ``summary``).
    """

    def __init__(self) -> None:
        self.enabled = True
        self.reset()

    def reset(self) -> None:
        self.records: list[dict[str, float]] = []
        self._last = 0.0
        self._current: dict[str, float] | None = None

    def __call__(self, phase: str) -> None:
        if not self.enabled:
            return
        sync()
        now = time.perf_counter()
        if phase == "begin":
            self._current = {}
            self.records.append(self._current)
        elif self._current is not None:
            self._current[phase] = now - self._last
        self._last = now

    def summary(self, skip: int = 0) -> dict[str, float]:
        """Mean milliseconds per phase (and their sum) over the records after the first ``skip``."""
        records = self.records[skip:] if len(self.records) > skip else self.records
        out = {
            f"{phase}_ms": 1000.0 * statistics.fmean(r.get(phase, 0.0) for r in records) if records else 0.0
            for phase in PHASES
        }
        out["step_total_ms"] = sum(out[f"{phase}_ms"] for phase in PHASES)
        out["updates"] = float(sum(1 for r in records if "step" in r))
        out["timed_batches"] = float(len(records))
        return out


def tensors_mb(tensors: Any) -> float:
    """Total size of an iterable of tensors in MiB."""
    return sum(t.numel() * t.element_size() for t in tensors if isinstance(t, Tensor)) / _MIB


def optimizer_state_mb(optimizer: torch.optim.Optimizer | None) -> float:
    """Size of an optimizer's state (e.g. SGD momentum buffers) in MiB."""
    if optimizer is None:
        return 0.0
    return tensors_mb(value for state in optimizer.state.values() for value in state.values())


def count_operations(step: Callable[[], Any], device: torch.device, batches: int) -> dict[str, float]:
    """Run ``step`` ``batches`` times under ``torch.profiler`` and count operators and GPU kernels.

    Returns per-batch averages: ``aten_ops`` (every ATen operator call, nested calls included) and, on
    CUDA, ``gpu_kernels`` (device kernel launches). Many tiny kernels at batch size 1 point to launch
    overhead rather than arithmetic as the cost.
    """
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof:
        for _ in range(batches):
            step()
        sync()
    events = list(prof.events())
    aten = sum(1 for event in events if event.name.startswith("aten::"))
    kernels = sum(1 for event in events if str(getattr(event, "device_type", "")).endswith("CUDA"))
    return {"aten_ops": aten / max(1, batches), "gpu_kernels": kernels / max(1, batches)}


def layer_change_rows(
    names: list[str],
    params: list[nn.Parameter],
    before: list[Tensor],
    norm_modules: list[str],
    *,
    loop: int,
    corruption: str,
    severity: int,
) -> list[dict[str, Any]]:
    """Per adapted tensor: mean |change| and mean |change| / mean |original|, with depth in 0..1.

    Depth is the layer's position among *all* normalization layers (``norm_modules``), so partially
    trained models stay comparable with fully trained ones.
    """
    denominator = max(1, len(norm_modules) - 1)
    depth_of = {name: index / denominator for index, name in enumerate(norm_modules)}
    rows = []
    for name, parameter, original in zip(names, params, before):
        module_name, kind = name.rsplit(".", 1)
        change = (parameter.detach().float().cpu() - original.float().cpu()).abs().mean().item()
        scale = original.float().cpu().abs().mean().item()
        rows.append(
            {
                "loop": loop,
                "corruption": corruption,
                "severity": severity,
                "layer": module_name,
                "param": kind,
                "depth": depth_of.get(module_name, float("nan")),
                "abs_change": change,
                "rel_change": change / (scale + 1e-12),
            }
        )
    return rows


__all__ = [
    "PHASES",
    "PhaseTimer",
    "StreamRecorder",
    "count_operations",
    "layer_change_rows",
    "optimizer_state_mb",
    "tensors_mb",
]
