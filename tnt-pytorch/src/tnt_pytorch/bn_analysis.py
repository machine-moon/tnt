"""Experiment 7: per-layer BatchNorm statistics (why small batches break), forward passes only.

For every BatchNorm layer of the *unadapted* model (eval mode, so the features are the pretrained
model's own) and every corruption, it compares three sets of per-channel statistics of the layer's
input:

* **source**: the running mean/variance stored from training (clean ImageNet);
* **target**: computed over all images of the corrupted split (the "true" weather statistics);
* **batch**: computed from groups of 1, 4, 16 or 64 consecutive images.

and reports two distances per layer:

* **shift** = distance(source, target): how far the weather moves this layer's statistics;
* **noise at batch b** = mean over groups of distance(batch, target): how unreliable a batch of b
  images is here.

Distance, averaged over channels: for the mean, ``|mu_a - mu_b| / sqrt(var_source + eps)`` (in units
of the training standard deviation); for the variance, ``|log(var_a + eps) - log(var_b + eps)|``.

Every image contributes the same number of values to a layer (its spatial positions or tokens), so
the statistics of a group of images are the averages of the per-image moments. That lets one pass
compute any group size, as long as each group size divides the loader's batch size.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from tnt_pytorch.bn_stats import batchnorm_layers, find_pooled_batchnorms
from tnt_pytorch.config import Config
from tnt_pytorch.device import configure_determinism, move_model, resolve_device, seed_everything
from tnt_pytorch.evaluate import resolve_preprocessing, split_dataset, split_loader
from tnt_pytorch.models import build_model

EPS = 1e-5


def stage_of(name: str) -> str:
    """``stages.1.blocks.0.mlp.ln1.bn`` -> ``stages.1``; ``blocks.3.1.bn2`` -> ``blocks.3``; ``bn1`` -> ``bn1``."""
    parts = name.split(".")
    if len(parts) >= 2 and parts[1].isdigit():
        return ".".join(parts[:2])
    return parts[0]


def per_image_moments(x: Tensor, batch: int) -> tuple[Tensor, Tensor, int]:
    """Per-image, per-channel mean and mean of squares of a BatchNorm input, plus values per image.

    Handles ``[B, C, ...]`` (BatchNorm2d, or BatchNorm1d on ``[B, C, L]``) and ``[B * T, C]`` (BatchNorm1d
    on tokens flattened into the batch dimension, as in LeViT; T = 1 after pooling).
    """
    x = x.detach().float()
    channels = x.shape[1]
    if x.dim() == 2:
        grouped = x.reshape(batch, -1, channels)
    else:
        grouped = x.movedim(1, -1).reshape(batch, -1, channels)
    return grouped.mean(dim=1).double(), grouped.pow(2).mean(dim=1).double(), int(grouped.shape[1])


def _distances(
    mean_a: Tensor, var_a: Tensor, mean_b: Tensor, var_b: Tensor, var_source: Tensor
) -> tuple[Tensor, Tensor]:
    """Channel-averaged distances; ``*_a`` may carry a leading group dimension (one result per group)."""
    mean_term = ((mean_a - mean_b).abs() / torch.sqrt(var_source + EPS)).mean(dim=-1)
    var_term = (torch.log(var_a.clamp_min(0) + EPS) - torch.log(var_b.clamp_min(0) + EPS)).abs().mean(dim=-1)
    return mean_term, var_term


class _Collector:
    def __init__(self, model: nn.Module) -> None:
        self.layers = batchnorm_layers(model)
        self.batch = 0
        self.moments: dict[str, tuple[Tensor, Tensor, int]] = {}
        self.handles = [module.register_forward_pre_hook(self._hook(name)) for name, module in self.layers]

    def _hook(self, name: str) -> Any:
        def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            self.moments[name] = per_image_moments(inputs[0], self.batch)

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def analyze_split(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    batch_sizes: Sequence[int],
    *,
    max_batches: int | None = None,
) -> list[dict[str, Any]]:
    """Two passes over one split: target statistics first, then shift and per-group-size noise."""
    collector = _Collector(model)
    names = [name for name, _ in collector.layers]
    source = {
        name: (module.running_mean.detach().double().cpu(), module.running_var.detach().double().cpu())
        for name, module in collector.layers
        if isinstance(module.running_mean, Tensor) and isinstance(module.running_var, Tensor)
    }
    sums: dict[str, list[Any]] = {}
    images = 0
    values_per_image: dict[str, int] = {}

    def batches() -> Any:
        for index, (inputs, _targets) in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            yield inputs.to(device)

    try:
        with torch.inference_mode():
            for x in batches():
                collector.batch = int(x.shape[0])
                model(x)
                images += collector.batch
                for name, (m, q, n) in collector.moments.items():
                    entry = sums.setdefault(name, [0.0, 0.0])
                    entry[0] = entry[0] + m.sum(dim=0).cpu()
                    entry[1] = entry[1] + q.sum(dim=0).cpu()
                    values_per_image[name] = n
            if images == 0:
                raise ValueError("the split gave no batches")
            target = {}
            for name, (sum_m, sum_q) in sums.items():
                mean = sum_m / images
                target[name] = (mean, sum_q / images - mean.pow(2))
            noise: dict[tuple[str, int], list[float]] = {}
            for x in batches():
                collector.batch = int(x.shape[0])
                for size in batch_sizes:
                    if collector.batch % size:
                        raise ValueError(f"group size {size} must divide the loader batch size {collector.batch}")
                model(x)
                for name, (m, q, _n) in collector.moments.items():
                    if name not in source:
                        continue
                    m, q = m.cpu(), q.cpu()
                    for size in batch_sizes:
                        group_m = m.reshape(-1, size, m.shape[1]).mean(dim=1)
                        group_q = q.reshape(-1, size, q.shape[1]).mean(dim=1)
                        group_v = group_q - group_m.pow(2)
                        acc = noise.setdefault((name, size), [0.0, 0.0, 0.0])
                        d_mean, d_var = _distances(group_m, group_v, *target[name], source[name][1])
                        acc[0] += float(d_mean.sum().item())
                        acc[1] += float(d_var.sum().item())
                        acc[2] += int(group_m.shape[0])
    finally:
        collector.close()

    rows = []
    depth_den = max(1, len(names) - 1)
    for index, name in enumerate(names):
        if name not in source or name not in target:
            continue
        shift_mean, shift_var = (float(d.item()) for d in _distances(*source[name], *target[name], source[name][1]))
        row: dict[str, Any] = {
            "layer": name,
            "stage": stage_of(name),
            "index": index,
            "depth": index / depth_den,
            "channels": int(source[name][0].numel()),
            "values_per_image": values_per_image.get(name, 0),
            "shift_mean": shift_mean,
            "shift_var": shift_var,
        }
        for size in batch_sizes:
            acc = noise.get((name, size), [0.0, 0.0, 0.0])
            row[f"noise_mean_b{size}"] = acc[0] / acc[2] if acc[2] else float("nan")
            row[f"noise_var_b{size}"] = acc[1] / acc[2] if acc[2] else float("nan")
        rows.append(row)
    return rows


def run_bn_analysis(config: Config, out_dir: Path, batch_sizes: Sequence[int] = (1, 4, 16, 64)) -> list[dict[str, Any]]:
    """Run ``analyze_split`` on every split of ``config`` and write ``bn_stats.csv`` into ``out_dir``."""
    config.validate()
    batch_sizes = tuple(sorted({int(size) for size in batch_sizes}))
    if not batch_sizes or batch_sizes[0] < 1:
        raise ValueError("batch sizes must be positive")
    device = resolve_device(config.runtime.device)
    configure_determinism(config.runtime.deterministic)
    seed_everything(config.runtime.seed, device)
    model, spec = build_model(config.model)
    model = move_model(model, device).eval()
    if not batchnorm_layers(model):
        raise ValueError(f"{spec.name} has no BatchNorm layers: experiment 7 only applies to BatchNorm models")
    side = spec.crop_size or spec.input_size or 224
    pooled = set(find_pooled_batchnorms(model, (3, side, side)))
    preprocessing = resolve_preprocessing(config, spec)
    rows: list[dict[str, Any]] = []
    for severity in config.data.severities:
        for corruption in config.data.corruptions:
            dataset = split_dataset(config, spec, corruption, severity, preprocessing)
            loader = split_loader(dataset, config, device)
            for row in analyze_split(model, loader, device, batch_sizes, max_batches=config.runtime.max_batches):
                rows.append(
                    {
                        "model": spec.name,
                        "corruption": corruption,
                        "severity": severity,
                        "images": len(dataset),
                        "pooled": row["layer"] in pooled,
                        **row,
                    }
                )
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out_dir / "bn_stats.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


__all__ = ["analyze_split", "per_image_moments", "run_bn_analysis", "stage_of"]
