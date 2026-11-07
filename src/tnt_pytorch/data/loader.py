"""Deterministic DataLoader construction."""

from __future__ import annotations

import multiprocessing
import random

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from tnt_pytorch.device import pin_memory


def _worker_init(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def make_loader(
    dataset: Dataset[tuple[Tensor, int]],
    *,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    """Build a deterministic loader without DataLoader-level shuffling."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")

    if num_workers > 0 and multiprocessing.current_process().name == "MainProcess":
        # The host has a small /dev/shm; set this before workers start. Changing the
        # strategy inside a spawned worker deadlocks loader shutdown.
        torch.multiprocessing.set_sharing_strategy("file_system")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory(device),
        worker_init_fn=_worker_init if num_workers else None,
        persistent_workers=False,
        prefetch_factor=2 if num_workers > 0 else None,
        multiprocessing_context="spawn" if num_workers > 0 else None,
    )


__all__ = ["make_loader"]
