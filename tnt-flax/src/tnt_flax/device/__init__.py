"""Pre-JAX environment policy and runtime device helpers."""

from __future__ import annotations

import os
import random
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

_BACKENDS = {"cpu": "cpu", "gpu": "cuda", "cuda": "cuda", "tpu": "tpu"}


def _jax_imported() -> bool:
    return any(name == "jax" or name.startswith("jax.") for name in sys.modules)


def configure_runtime(
    backend: str = "auto",
    *,
    preallocate: bool = False,
    matmul_precision: str | None = "high",
) -> None:
    """Set JAX environment options before JAX is imported."""
    if not isinstance(backend, str):
        raise TypeError("backend must be a string")
    value = backend.lower()
    if value not in ("auto", *_BACKENDS):
        raise ValueError("backend must be auto, cpu, gpu, cuda, or tpu")
    if _jax_imported() and value != "auto":
        import jax

        actual = {"cpu": "cpu", "cuda": "gpu", "gpu": "gpu", "tpu": "tpu"}[_BACKENDS[value]]
        if jax.default_backend() != actual:
            raise RuntimeError("configure_runtime() must run before importing JAX")
    elif value != "auto":
        os.environ["JAX_PLATFORMS"] = _BACKENDS[value]
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true" if preallocate else "false"
    if matmul_precision is not None:
        os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = matmul_precision


def set_visible_cuda(indices: Iterable[int]) -> None:
    """Set CUDA_VISIBLE_DEVICES before JAX initializes."""
    if _jax_imported():
        raise RuntimeError("set_visible_cuda() must run before importing JAX")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in indices)


def configure_single_chip(chip: int) -> None:
    """Expose one local TPU chip before JAX initializes."""
    if _jax_imported():
        raise RuntimeError("configure_single_chip() must run before importing JAX")
    os.environ["TPU_PROCESS_BOUNDS"] = "1,1,1"
    os.environ["TPU_VISIBLE_CHIPS"] = str(chip)


def configure_multihost(
    coordinator_address: str,
    *,
    process_count: int,
    process_index: int,
    process_bounds: Sequence[int] | None = None,
) -> None:
    """Configure one process of a multi-host JAX run before importing JAX."""
    if _jax_imported():
        raise RuntimeError("configure_multihost() must run before importing JAX")
    host, separator, port = coordinator_address.rpartition(":")
    if not separator or not host or not port.isdigit() or not 1 <= int(port) <= 65535:
        raise ValueError("coordinator_address must be host:port")
    if process_count < 1 or not 0 <= process_index < process_count:
        raise ValueError("process_index must be in [0, process_count)")
    os.environ["JAX_COORDINATOR_ADDRESS"] = coordinator_address
    os.environ["JAX_PROCESS_COUNT"] = str(process_count)
    os.environ["JAX_PROCESS_INDEX"] = str(process_index)
    if process_bounds is not None:
        if len(process_bounds) != 3 or any(axis < 1 for axis in process_bounds):
            raise ValueError("process_bounds must be three positive integers")
        os.environ["TPU_PROCESS_BOUNDS"] = ",".join(str(axis) for axis in process_bounds)


@dataclass(frozen=True)
class DeviceInfo:
    """Summary of the active JAX runtime."""

    backend: str
    device_count: int
    local_device_count: int
    process_index: int
    process_count: int
    device_kinds: tuple[str, ...]


def device_info() -> DeviceInfo:
    """Summarize the active JAX runtime, importing JAX lazily."""
    import jax

    return DeviceInfo(
        backend=jax.default_backend(),
        device_count=jax.device_count(),
        local_device_count=jax.local_device_count(),
        process_index=jax.process_index(),
        process_count=jax.process_count(),
        device_kinds=tuple(device.device_kind for device in jax.devices()),
    )


def seed_everything(seed: int) -> None:
    """Seed Python and NumPy; JAX randomness is explicit via rng_key()."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    np.random.seed(seed)


def rng_key(seed: int):
    """Return an explicit JAX PRNG key."""
    import jax

    return jax.random.key(seed)


def make_mesh(axis_names: Sequence[str] = ("data",), *, devices: Sequence | None = None):
    """Create a JAX mesh over visible devices."""
    import jax
    import numpy as np
    from jax.sharding import Mesh

    selected = list(jax.devices()) if devices is None else list(devices)
    shape = (len(selected),) if len(axis_names) == 1 else None
    if shape is None:
        raise ValueError("only a one-dimensional data mesh is supported")
    return Mesh(np.asarray(selected, dtype=object).reshape(shape), tuple(axis_names))


def replicate(value, mesh):
    """Replicate a value across a mesh."""
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    return jax.device_put(value, NamedSharding(mesh, P()))


def shard_batch(value, mesh, *, axis_name: str = "data"):
    """Shard the leading batch axis across a named mesh axis."""
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    return jax.device_put(value, NamedSharding(mesh, P(axis_name)))


__all__ = [
    "DeviceInfo",
    "configure_multihost",
    "configure_runtime",
    "configure_single_chip",
    "device_info",
    "make_mesh",
    "replicate",
    "rng_key",
    "seed_everything",
    "set_visible_cuda",
    "shard_batch",
]
