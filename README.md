# TENT: ImageNet-C weather

Two minimal implementations of Tent, the fully test-time adaptation method from:

> Dequan Wang, Evan Shelhamer, Shaoteng Liu, Bruno Olshausen, Trevor Darrell. **Tent: Fully Test-Time Adaptation by Entropy Minimization.** ICLR 2021. [arXiv:2006.10726](https://arxiv.org/abs/2006.10726).

Both projects are intentionally scoped to **ImageNet-C weather** corruptions: `snow`, `frost`, `fog`, `brightness`.

| Project | Stack | Scope |
|---|---|---|
| [`tnt-pytorch`](tnt-pytorch/) | PyTorch, torchvision, timm | CPU, CUDA 12/13, TorchTPU |
| [`tnt-flax`](tnt-flax/) | Flax NNX, JAX, Optax, Grain | CPU, CUDA 12/13, TPU |

## Quick start

```bash
cd tnt-pytorch
uv sync
uv run tnt-pytorch download --root data
uv run tnt-pytorch eval --config cfgs/imagenet_c_weather.yaml
```

```bash
cd tnt-flax
uv sync
uv run tnt-flax download --root data
uv run tnt-flax eval --config cfgs/imagenet_c_weather.yaml
```

Both use the paper's ImageNet optimization setting by default: SGD momentum, batch size 64, learning rate 2.5e-4, one update per batch, reset per corruption × severity.

## Method

Tent discards source normalization statistics, estimates target batch statistics, and optimizes only the affine scale and shift of normalization layers by prediction entropy minimization:

```text
H(y_hat) = -sum_c p(y_hat_c) log p(y_hat_c)
```

Only normalization layers are adapted. There is no last-layer or full-model fallback.

## Reproducibility

Dataset order is an explicit seeded index array. DataLoader and Grain shuffling are not used, so worker count cannot change sample order. Runs write the resolved config, JSON metrics, and CSV metrics.

## Paper notes

See [`docs/tent-paper-notes.md`](docs/tent-paper-notes.md).

## License

Apache-2.0. The original TENT code is MIT licensed; attribution is retained in each project's `NOTICE`.
