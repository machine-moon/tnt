"""Adapt any Flax NNX model with Tent in a few lines."""

from __future__ import annotations

import jax.numpy as jnp
import optax
from flax import nnx

from tnt_flax import Tent, collect_params, configure_model, parameter_summary
from tnt_flax.models import ResNet


def main() -> None:
    model = ResNet(depth=18, num_classes=1000, rngs=nnx.Rngs(0))
    model = configure_model(model)
    trainable, names = collect_params(model)
    optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=trainable)
    tented = Tent(model, optimizer, steps=1, episodic=False)
    logits = tented(jnp.ones((2, 224, 224, 3)))
    print("logits:", logits.shape)
    print("adaptable parameters:", names)
    print("summary:", parameter_summary(model, trainable))


if __name__ == "__main__":
    main()
