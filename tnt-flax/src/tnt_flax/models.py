"""NNX models, construction, and safetensors checkpoints."""

from __future__ import annotations

import importlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from safetensors.numpy import load_file, save_file

from tnt_flax.config import ModelConfig, ModelSpec


class TinyCNN(nnx.Module):
    """Small NHWC BatchNorm CNN for CPU tests."""

    def __init__(self, num_classes: int = 1000, *, rngs: nnx.Rngs) -> None:
        self.conv1 = nnx.Conv(3, 8, (3, 3), padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(8, rngs=rngs)
        self.conv2 = nnx.Conv(8, 16, (3, 3), strides=(2, 2), padding="SAME", rngs=rngs)
        self.bn2 = nnx.BatchNorm(16, rngs=rngs)
        self.fc = nnx.Linear(16, num_classes, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = jax.nn.relu(self.bn1(self.conv1(x)))
        x = jax.nn.relu(self.bn2(self.conv2(x)))
        return self.fc(jnp.mean(x, axis=(1, 2)))


class BasicBlock(nnx.Module):
    """Two-convolution residual block."""

    def __init__(self, in_planes: int, planes: int, stride: int, *, rngs: nnx.Rngs) -> None:
        self.conv1 = nnx.Conv(
            in_planes,
            planes,
            (3, 3),
            strides=(stride, stride),
            padding=((1, 1), (1, 1)),
            use_bias=False,
            rngs=rngs,
        )
        self.bn1 = nnx.BatchNorm(planes, rngs=rngs)
        self.conv2 = nnx.Conv(planes, planes, (3, 3), padding=((1, 1), (1, 1)), use_bias=False, rngs=rngs)
        self.bn2 = nnx.BatchNorm(planes, rngs=rngs)
        if stride != 1 or in_planes != planes:
            self.downsample = nnx.Sequential(
                nnx.Conv(in_planes, planes, (1, 1), strides=(stride, stride), use_bias=False, rngs=rngs),
                nnx.BatchNorm(planes, rngs=rngs),
            )

    def __call__(self, x: jax.Array) -> jax.Array:
        residual = self.downsample(x) if hasattr(self, "downsample") else x
        out = jax.nn.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return jax.nn.relu(out + residual)


class ResNet(nnx.Module):
    """ResNet-18 or ResNet-34 for ImageNet inputs."""

    def __init__(self, *, depth: int = 18, num_classes: int = 1000, rngs: nnx.Rngs) -> None:
        blocks = {18: (2, 2, 2, 2), 34: (3, 4, 6, 3)}.get(depth)
        if blocks is None:
            raise ValueError("only ResNet depths 18 and 34 are supported")
        self.conv1 = nnx.Conv(
            3,
            64,
            (7, 7),
            strides=(2, 2),
            padding=((3, 3), (3, 3)),
            use_bias=False,
            rngs=rngs,
        )
        self.bn1 = nnx.BatchNorm(64, rngs=rngs)
        self.layer1 = self._layer(64, 64, blocks[0], stride=1, rngs=rngs)
        self.layer2 = self._layer(64, 128, blocks[1], stride=2, rngs=rngs)
        self.layer3 = self._layer(128, 256, blocks[2], stride=2, rngs=rngs)
        self.layer4 = self._layer(256, 512, blocks[3], stride=2, rngs=rngs)
        self.fc = nnx.Linear(512, num_classes, rngs=rngs)

    @staticmethod
    def _layer(in_planes: int, planes: int, blocks: int, *, stride: int, rngs: nnx.Rngs) -> nnx.Module:
        layers: list[nnx.Module] = []
        for block_index in range(blocks):
            layers.append(BasicBlock(in_planes, planes, stride if block_index == 0 else 1, rngs=rngs))
            in_planes = planes
        return nnx.Sequential(*layers)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = jax.nn.relu(self.bn1(self.conv1(x)))
        x = nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding="SAME")
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(jnp.mean(x, axis=(1, 2)))


def build_model(config: ModelConfig, *, seed: int = 0) -> tuple[nnx.Module, ModelSpec]:
    """Build an NNX model and its preprocessing metadata."""
    if config.source == "tiny":
        model = TinyCNN(config.num_classes, rngs=nnx.Rngs(seed))
        spec = ModelSpec("tiny", "tiny", config.normalize or "imagenet", config.num_classes, input_size=224)
    elif config.source == "resnet":
        depth = int(config.name.removeprefix("resnet"))
        model = ResNet(depth=depth, num_classes=config.num_classes, rngs=nnx.Rngs(seed))
        spec = ModelSpec(
            config.name,
            "resnet",
            config.normalize or "imagenet",
            config.num_classes,
            logits_fn=config.logits,
            input_size=224,
        )
    elif config.source == "custom":
        if not config.factory:
            raise ValueError("source='custom' requires model.factory='module:callable'")
        module_name, separator, attribute = config.factory.partition(":")
        if not separator or not module_name or not attribute:
            raise ValueError("model.factory must have the form 'module:callable'")
        model = getattr(importlib.import_module(module_name), attribute)()
        if not isinstance(model, nnx.Module):
            raise TypeError("custom factory must return a flax.nnx.Module")
        spec = ModelSpec(config.name, "custom", config.normalize or "none", config.num_classes, logits_fn=config.logits)
    else:
        raise ValueError(f"unknown model source {config.source!r}")
    if config.checkpoint is not None:
        load_safetensors(model, config.checkpoint)
    return model, spec


def save_safetensors(model: nnx.Module, path: str | Path) -> Path:
    """Save all NNX variable arrays to a safetensors file."""
    flat = {
        ".".join(str(part) for part in state_path): np.asarray(value[...])
        for state_path, value in nnx.to_flat_state(nnx.state(model))
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_file(flat, str(destination))
    return destination


def load_safetensors(model: nnx.Module, path: str | Path) -> nnx.Module:
    """Load a safetensors file produced by :func:`save_safetensors`."""
    payload = load_file(str(path))
    flat = []
    for state_path, _ in nnx.to_flat_state(nnx.state(model)):
        key = ".".join(str(part) for part in state_path)
        if key not in payload:
            raise KeyError(f"checkpoint is missing {key!r}")
        flat.append((state_path, payload[key]))
    nnx.update(model, nnx.from_flat_state(flat))
    return model


__all__ = [
    "BasicBlock",
    "ModelConfig",
    "ModelSpec",
    "ResNet",
    "TinyCNN",
    "build_model",
    "load_safetensors",
    "save_safetensors",
]
