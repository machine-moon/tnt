from pathlib import Path

import jax.numpy as jnp
from flax import nnx

from tnt_flax.models import TinyCNN, load_safetensors, save_safetensors


def test_safetensors_roundtrip(tmp_path: Path) -> None:
    model = TinyCNN(10, rngs=nnx.Rngs(0))
    inputs = jnp.ones((2, 16, 16, 3))
    before = model(inputs)
    path = save_safetensors(model, tmp_path / "model.safetensors")
    other = TinyCNN(10, rngs=nnx.Rngs(1))
    load_safetensors(other, path)
    assert jnp.allclose(before, other(inputs), atol=1e-6)
