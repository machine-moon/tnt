"""Measurement helpers: a ``BatchObserver`` for cost and predictions, and layer-wise parameter change."""

from __future__ import annotations

import statistics
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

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
        self._kept: dict[str, list[np.ndarray]] = {"indices": [], "labels": [], "preds": [], "entropy": []}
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


__all__ = ["StreamRecorder", "layer_change_rows"]
