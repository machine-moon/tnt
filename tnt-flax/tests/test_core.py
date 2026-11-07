import jax
import jax.numpy as jnp
import optax
from flax import nnx

from tnt_flax import Norm, Tent, collect_params, configure_model, softmax_entropy
from tnt_flax.models import TinyCNN
from tnt_flax.tent import configure_batch_norm


def test_entropy_matches_manual_formula() -> None:
    logits = jnp.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    probabilities = jnp.exp(logits) / jnp.exp(logits).sum(axis=-1, keepdims=True)
    expected = -(probabilities * jnp.log(probabilities)).sum(axis=-1)
    assert jnp.allclose(softmax_entropy(logits), expected)


def test_configure_uses_batch_statistics() -> None:
    model = TinyCNN(10, rngs=nnx.Rngs(0))
    configure_model(model)
    assert model.bn1.use_running_average is False
    filter_, names = collect_params(model)
    assert names == ("bn1.bias", "bn1.scale", "bn2.bias", "bn2.scale")
    assert len(nnx.to_flat_state(nnx.state(model, filter_))) == 4


def test_tent_updates_only_norm_params_and_resets() -> None:
    model = configure_model(TinyCNN(10, rngs=nnx.Rngs(0)))
    filter_, _ = collect_params(model)
    optimizer = nnx.Optimizer(model, optax.adam(1e-2), wrt=filter_)
    tented = Tent(model, optimizer)
    before = nnx.to_pure_dict(nnx.state(model))
    tented(jnp.ones((4, 16, 16, 3)))
    after = nnx.to_pure_dict(nnx.state(model))
    assert not jnp.allclose(before["bn1"]["scale"], after["bn1"]["scale"])
    assert jnp.allclose(before["conv1"]["kernel"], after["conv1"]["kernel"])
    tented.reset()
    reset = nnx.to_pure_dict(nnx.state(model))
    assert jax.tree.map(lambda a, b: bool(jnp.allclose(a, b)), before, reset)


def test_norm_baseline() -> None:
    model = TinyCNN(10, rngs=nnx.Rngs(0))
    normed = Norm(model)
    assert model.bn1.use_running_average is False
    assert normed(jnp.ones((2, 16, 16, 3))).shape == (2, 10)
    normed.reset()


def test_source_uses_running_statistics() -> None:
    model = TinyCNN(10, rngs=nnx.Rngs(0))
    configure_batch_norm(model, use_running_average=True)
    assert model.bn1.use_running_average is True
