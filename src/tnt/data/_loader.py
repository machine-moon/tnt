"""Order-preserving DataLoader construction."""

import os

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from tnt._validate import check_int


def stream_loader(
    dataset: Dataset[tuple[Tensor, int]], *, batch_size: int, workers: int, pin_memory: bool = False
) -> DataLoader[tuple[Tensor, int]]:
    """Batch a dataset in its own order, decoding in spawned worker processes.

    Args:
        dataset: The dataset, already in stream order.
        batch_size: Images per batch.
        workers: Worker processes; 0 decodes in the calling process.
        pin_memory: Pin batches for faster host-to-GPU copies.

    Returns:
        The loader.

    Raises:
        TypeError: If batch_size or workers is not an integer.
        ValueError: If batch_size is not positive or workers is negative.
    """
    check_int(batch_size, "batch_size", minimum=1)
    check_int(workers, "workers", minimum=0)
    if workers:
        _share_through_files()
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"  # workers only decode; keep TorchTPU out of them
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        multiprocessing_context="spawn" if workers else None,
        prefetch_factor=2 if workers else None,
        worker_init_fn=_worker_init if workers else None,
    )


def _share_through_files() -> None:
    torch.multiprocessing.set_sharing_strategy("file_system")  # tolerates small /dev/shm


def _worker_init(_: int) -> None:
    _share_through_files()
