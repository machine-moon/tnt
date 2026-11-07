"""The cell runner: stream seeded ImageNet-C cells through a source or TENT model."""

import logging
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tnt._validate import check, check_int, check_type
from tnt.data import ImageNetC, Preprocess, stream_loader
from tnt.device import autocast, configure_determinism, resolve_device, seed_everything, synchronize
from tnt.experiment._metrics import StreamMetrics, measure
from tnt.experiment._outputs import write_cell
from tnt.experiment._profile import METHODS, Cell, Method, OptimizerSettings, Profile
from tnt.models import build_model, enable_gradient_checkpointing
from tnt.tent import ParameterShare, Tent, adapted_parameters, configure, parameter_share

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Where and how cells run; none of these change results.

    Attributes:
        data_root: ImageNet-C directory holding the weather corruption folders.
        output: Deliverable directory.
        device: Device string for resolve_device.
        workers: Image-decoding worker processes; 0 decodes in the main process.

    Raises:
        TypeError: If a field has the wrong type.
        ValueError: If workers is negative.
    """

    data_root: Path
    output: Path
    device: str = "auto"
    workers: int = 4

    def __post_init__(self) -> None:
        check_type(self.data_root, Path, "data_root")
        check_type(self.output, Path, "output")
        check_int(self.workers, "workers", minimum=0)


@dataclass(frozen=True, slots=True)
class _Model:
    runner: nn.Module
    preprocess: Preprocess
    share: ParameterShare


def run_cells(profile: Profile, cells: Sequence[Cell], options: RunOptions) -> list[dict[str, Any]]:
    """Run cells in order, writing each to the deliverable as it finishes.

    One model is built per method; a TENT model is reset before every cell, so each cell starts from
    the source model.

    Args:
        profile: The sweep the cells belong to.
        cells: Cells to run.
        options: Run location and device.

    Returns:
        The summary rows of the finished cells.

    Raises:
        ValueError: If a cell does not belong to the profile.
        FileNotFoundError: If data or weights are missing.
        RuntimeError: If the device is unavailable.
    """
    foreign = sorted(str(cell) for cell in set(cells) - set(profile.cells()))
    check(not foreign, f"cells outside profile {profile.name}: {foreign}")
    device = resolve_device(options.device)
    configure_determinism()
    torch.set_float32_matmul_precision(profile.matmul_precision)
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        group = [cell for cell in cells if cell.method == method]
        if group:
            model = _prepare(profile, method, device)
            rows += [_run_cell(profile, cell, model, device, options) for cell in group]
            del model
    return rows


def build_optimizer(settings: OptimizerSettings, parameters: Sequence[nn.Parameter]) -> torch.optim.Optimizer:
    """Build the TENT optimizer.

    Args:
        settings: Optimizer settings.
        parameters: Parameters to optimize.

    Returns:
        The optimizer.
    """
    if settings.name == "adam":
        return torch.optim.Adam(parameters, lr=settings.lr, betas=settings.betas, weight_decay=settings.weight_decay)
    return torch.optim.SGD(parameters, lr=settings.lr, momentum=settings.momentum, weight_decay=settings.weight_decay)


def _prepare(profile: Profile, method: Method, device: torch.device) -> _Model:
    settings = profile.model
    model, preprocess = build_model(settings.name, weights=settings.weights, sha256=settings.sha256)
    share = parameter_share(model)
    if method == "source":
        return _Model(model.to(device), preprocess, share)
    configure(model)
    if settings.gradient_checkpointing:
        enable_gradient_checkpointing(model)
    model.to(device)
    optimizer = build_optimizer(profile.optimizer, [parameter for _, parameter in adapted_parameters(model)])
    return _Model(Tent(model, optimizer), preprocess, share)


def _run_cell(profile: Profile, cell: Cell, model: _Model, device: torch.device, options: RunOptions) -> dict[str, Any]:
    started = time.perf_counter()
    seed_everything(cell.seed)
    tent = model.runner if isinstance(model.runner, Tent) else None
    if tent is not None:
        tent.reset()
    dataset = ImageNetC(options.data_root, cell.corruption, cell.severity, preprocess=model.preprocess, seed=cell.seed)
    loader = stream_loader(
        dataset, batch_size=profile.batch_size, workers=options.workers, pin_memory=device.type == "cuda"
    )
    metrics = StreamMetrics()
    with nullcontext() if tent is not None else torch.inference_mode():
        for images, labels in loader:
            targets = labels.numpy()
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            synchronize(device)
            batch_started = time.perf_counter()
            with autocast(device, profile.amp):
                logits = model.runner(images)
            predictions, loss_sum, entropy_sum = measure(logits, labels)
            seconds = time.perf_counter() - batch_started
            metrics.add(
                predictions, targets, loss_sum=loss_sum, entropy_sum=entropy_sum, seconds=seconds, time=time.time()
            )
    row = write_cell(options.output, cell, metrics, model.share)
    _log.info(
        "%s | %d images | accuracy %.2f%% | entropy %.3f | %.1f s",
        cell,
        row["examples"],
        100.0 * row["accuracy"],
        row["entropy"],
        time.perf_counter() - started,
    )
    return row
