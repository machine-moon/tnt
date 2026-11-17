"""Measurement helpers: a ``BatchObserver`` for cost, predictions, collapse and the confidence-shortcut
log, TENT's update size (experiment 9), per-phase timing, and memory accounting."""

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
from tnt_pytorch.tent import NORM_TYPES, softmax_entropy


class GradientLog:
    """Size of every TENT update (experiment 9), from optimizer hooks, so ``Tent`` itself is untouched.

    Before each ``optimizer.step()`` it records the L2 norm of the gradient over all adapted parameters
    (``grad_norm``); after the step, the L2 norm of how far those parameters moved (``update_norm``).
    Each norm costs one device sync per update, so it is off unless ``experiment.log_gradients`` is set.
    """

    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self.optimizer = optimizer
        self.grad_norms: list[float] = []
        self.update_norms: list[float] = []
        self._before: list[Tensor] = []
        self._handles = [
            optimizer.register_step_pre_hook(self._pre),
            optimizer.register_step_post_hook(self._post),
        ]

    def _params(self) -> list[Tensor]:
        return [p for group in self.optimizer.param_groups for p in group["params"]]

    def _pre(self, *_args: Any) -> None:
        params = self._params()
        grads = [p.grad.detach().float().flatten() for p in params if p.grad is not None]
        self.grad_norms.append(float(torch.linalg.vector_norm(torch.cat(grads)).item()) if grads else 0.0)
        self._before = [p.detach().clone() for p in params]

    def _post(self, *_args: Any) -> None:
        params = self._params()
        moved = [(p.detach() - b).float().flatten() for p, b in zip(params, self._before)]
        self.update_norms.append(float(torch.linalg.vector_norm(torch.cat(moved)).item()) if moved else 0.0)
        self._before = []

    def clear(self) -> None:
        self.grad_norms, self.update_norms, self._before = [], [], []

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


class StreamRecorder:
    """Plugs into ``evaluate(observer=...)``: step time, peak memory, per-image predictions, and an
    optional per-batch ``probe`` (used for the confidence-shortcut log: the scale of the norm layer
    right before the classifier, read after each batch's update).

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
        probe: Callable[[], float] | None = None,
        gradients: GradientLog | None = None,
    ) -> None:
        self.device = device
        self.gradients = gradients
        self.dataset_indices = dataset_indices
        self.keep_predictions = keep_predictions
        self.warmup_batches = warmup_batches
        self.probe = probe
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
            "loss": [],
        }
        self.probes: list[float] = []
        self.class_counts: dict[int, int] = {}
        self.confidence_sum = 0.0
        self._offset = 0
        self.peak_mb = 0.0
        self.baseline_mb = 0.0

    def begin(self) -> None:
        self._clear()
        if self.gradients is not None:
            self.gradients.clear()
        reset_peak_memory(self.device)
        self.baseline_mb = allocated_memory_mb(self.device)

    def batch(self, inputs: Tensor, targets: Tensor, logits: Tensor, seconds: float) -> None:
        count = int(targets.numel())
        self.seconds.append(seconds)
        self.counts.append(count)
        with torch.no_grad():
            logits = logits.float()
            preds = logits.argmax(dim=1)
            for label, n in zip(*np.unique(preds.cpu().numpy(), return_counts=True)):
                self.class_counts[int(label)] = self.class_counts.get(int(label), 0) + int(n)
            self.confidence_sum += float(logits.softmax(dim=1).max(dim=1).values.sum().item())
        if self.probe is not None:
            self.probes.append(float(self.probe()))
        if self.keep_predictions:
            with torch.no_grad():
                self._kept["indices"].append(self.dataset_indices[self._offset : self._offset + count])
                self._kept["labels"].append(targets.cpu().numpy())
                self._kept["preds"].append(preds.cpu().numpy())
                self._kept["entropy"].append(softmax_entropy(logits, dim=1).cpu().numpy())
                self._kept["confidence"].append(logits.softmax(dim=1).max(dim=1).values.cpu().numpy())
                # cross-entropy against the true label (uses labels: for analysis only, never for adaptation)
                self._kept["loss"].append(
                    torch.nn.functional.cross_entropy(logits, targets, reduction="none").cpu().numpy()
                )
        self._offset += count

    def end(self) -> None:
        self.peak_mb = peak_memory_mb(self.device)

    def summary(self) -> dict[str, float]:
        """Cost columns; the first ``warmup_batches`` steps are excluded when enough batches exist."""
        keep = slice(self.warmup_batches, None) if len(self.seconds) > self.warmup_batches else slice(None)
        timed, counts = self.seconds[keep], self.counts[keep]
        total = sum(timed)
        seen = sum(self.counts)
        return {
            "batches": len(self.seconds),
            "mean_batch_ms": 1000.0 * statistics.fmean(timed) if timed else 0.0,
            "median_batch_ms": 1000.0 * statistics.median(timed) if timed else 0.0,
            "images_per_s": sum(counts) / total if total > 0 else 0.0,
            "peak_memory_mb": self.peak_mb,
            "baseline_memory_mb": self.baseline_mb,
            # share of all predictions that went to the single most common class (near 1 = collapse)
            "collapse_rate": max(self.class_counts.values()) / seen if seen and self.class_counts else 0.0,
            "mean_confidence": self.confidence_sum / seen if seen else 0.0,
            "probe_first": self.probes[0] if self.probes else float("nan"),
            "probe_last": self.probes[-1] if self.probes else float("nan"),
            **self._gradient_summary(),
        }

    def _gradient_summary(self) -> dict[str, float]:
        grads = self.gradients.grad_norms if self.gradients is not None else []
        updates = self.gradients.update_norms if self.gradients is not None else []
        nan = float("nan")
        return {
            "grad_norm_first": grads[0] if grads else nan,
            "grad_norm_mean": statistics.fmean(grads) if grads else nan,
            "grad_norm_max": max(grads) if grads else nan,
            "update_norm_mean": statistics.fmean(updates) if updates else nan,
        }

    def predictions(self) -> dict[str, np.ndarray] | None:
        if not self.keep_predictions or not self._kept["preds"]:
            return None
        out = {key: np.concatenate(value) for key, value in self._kept.items()}
        if self.probes:
            # one value per batch; batch b covers images sum(counts[:b]) .. sum(counts[:b+1])
            out["probe_per_batch"] = np.asarray(self.probes, dtype=np.float64)
            out["batch_sizes"] = np.asarray(self.counts, dtype=np.int64)
        if self.gradients is not None and self.gradients.grad_norms:
            # one value per update (one update per batch for TENT with steps=1)
            out["grad_norm"] = np.asarray(self.gradients.grad_norms, dtype=np.float64)
            out["update_norm"] = np.asarray(self.gradients.update_norms, dtype=np.float64)
            out["batch_sizes"] = np.asarray(self.counts, dtype=np.int64)
        return out


def norm_scale_probe(model: nn.Module, module_name: str) -> Callable[[], float]:
    """Mean |scale| (gamma) of one normalization layer, for the confidence-shortcut log."""
    module = dict(model.named_modules()).get(module_name)
    weight = getattr(module, "weight", None)
    if not isinstance(module, NORM_TYPES) or not isinstance(weight, Tensor):
        raise ValueError(f"track_norm: {module_name!r} is not a normalization layer with a scale parameter")
    return lambda: float(weight.detach().abs().mean().item())


PHASES = ("forward", "loss", "backward", "step")
_MIB = 1024 * 1024


class PhaseTimer:
    """``on_phase`` hook for ``Tent``: wall time of each phase of every adaptation step.

    The device is synchronized at every mark, so each phase's time is the work actually done in it.
    Batches that skip the update record no "backward"/"step" (counted as 0 ms in ``summary``).
    """

    def __init__(self, device: torch.device = torch.device("cpu")) -> None:
        self.device = device
        self.enabled = True
        self.reset()

    def reset(self) -> None:
        self.records: list[dict[str, float]] = []
        self._last = 0.0
        self._current: dict[str, float] | None = None

    def __call__(self, phase: str) -> None:
        if not self.enabled:
            return
        sync(self.device)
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


__all__ = [
    "PHASES",
    "GradientLog",
    "PhaseTimer",
    "StreamRecorder",
    "norm_scale_probe",
    "optimizer_state_mb",
    "tensors_mb",
]
