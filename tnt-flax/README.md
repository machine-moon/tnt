# tnt-flax

Tent — fully test-time adaptation by entropy minimization — for Flax NNX, JAX, Optax, and Grain, scoped to the **ImageNet-C weather** corruptions:

`snow`, `frost`, `fog`, `brightness`.

BatchNorm uses target batch statistics; only affine normalization parameters are updated. Models without affine normalization parameters are rejected.

## Install

```bash
uv sync                 # CPU JAX
uv sync --extra cuda12
uv sync --extra cuda13
uv sync --extra tpu
```

`import tnt_flax` does not import JAX, so `tnt_flax.configure_runtime("cpu" | "gpu" | "tpu")` can run first.

## Data

```bash
uv run tnt-flax download --root data
```

Downloads the official ImageNet-C weather archive. Supported layouts:

```text
data/ImageNet-C/<corruption>/<severity>/<wnid>/*.JPEG
data/ImageNet-C/<corruption>/<severity>/*.JPEG + labels.npy
data/ImageNet-C/<corruption>.npy + labels.npy
```

## Evaluate

```bash
uv run tnt-flax eval --config cfgs/imagenet_c_weather.yaml
uv run tnt-flax eval --config cfgs/imagenet_c_weather.yaml --method source
uv run tnt-flax eval --config cfgs/imagenet_c_weather.yaml --method norm
```

Overrides: `--device`, `--seed`, `--max-batches`, `--num-examples`, `--data-root`, `--output-dir`.

The default config uses the included ResNet-18 with SGD momentum, batch size 64, and learning rate 2.5e-4. Set `model.checkpoint` to a safetensors file with the corresponding ResNet weights before running a real benchmark; the repository does not distribute pretrained weights.

## Library use

```python
import optax
from flax import nnx

from tnt_flax import Tent, collect_params, configure_model

model = configure_model(model)
trainable, names = collect_params(model)
optimizer = nnx.Optimizer(model, optax.sgd(2.5e-4, momentum=0.9), wrt=trainable)
adapted = Tent(model, optimizer)
logits = adapted(images)
adapted.reset()
```

Included NNX models: ResNet-18/34 and a tiny CNN for tests. Safetensors checkpoints are supported via `save_safetensors` / `load_safetensors`.

timm is PyTorch-only; to use timm weights in Flax, convert them to safetensors and load the matching NNX architecture.

## Reproducibility

Dataset order is an explicit seeded index array. Grain is used for deterministic batching and thread prefetching, not hidden shuffling. Every run writes `config.yaml`, `results.json`, and `metrics.csv`.

## Tests

```bash
uv run pytest -q
uv run ruff check .
uv run ty check
uv build
```

## Citation

```bibtex
@inproceedings{wang2021tent,
  title={Tent: Fully Test-Time Adaptation by Entropy Minimization},
  author={Wang, Dequan and Shelhamer, Evan and Liu, Shaoteng and Olshausen, Bruno and Darrell, Trevor},
  booktitle={International Conference on Learning Representations},
  year={2021},
  url={https://openreview.net/forum?id=uXl3bZLkr3c}
}
```

The original TENT code is MIT licensed; this port is Apache-2.0 and retains the original attribution in `NOTICE`.
