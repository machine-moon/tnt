# tnt-pytorch

Tent — fully test-time adaptation by entropy minimization — for PyTorch, scoped to the **ImageNet-C weather** corruptions:

`snow`, `frost`, `fog`, `brightness`.

The model adapts on unlabeled target batches by minimizing prediction entropy. BatchNorm uses target batch statistics and source running statistics are discarded; only affine normalization parameters are updated.

## Install

```bash
uv sync                       # CPU PyTorch (default)
uv sync --no-default-groups --group cu126 --group dev
uv sync --no-default-groups --group cu130 --group dev
uv sync --no-default-groups --group tpu --group dev
```

TPU uses native TorchTPU (`torch.device("tpu")`), not PyTorch/XLA.

## Data

```bash
uv run tnt-pytorch download --root data
```

This downloads the official ImageNet-C `weather.tar` into `data/ImageNet-C/`. The reader supports:

```text
data/ImageNet-C/<corruption>/<severity>/<wnid>/*.JPEG
data/ImageNet-C/<corruption>/<severity>/*.JPEG + labels.npy
data/ImageNet-C/<corruption>.npy + labels.npy
```

## Evaluate

```bash
uv run tnt-pytorch eval --config cfgs/imagenet_c_weather.yaml
uv run tnt-pytorch eval --config cfgs/imagenet_c_weather.yaml --method source
uv run tnt-pytorch eval --config cfgs/imagenet_c_weather.yaml --method norm
```

Useful overrides:

```bash
--device cpu --seed 0 --max-batches 2 --num-examples 128 --data-root data --output-dir outputs
```

The default config uses torchvision ResNet-50 with SGD momentum, batch size 64, and learning rate 2.5e-4, matching the TENT ImageNet setting.

## timm

timm is a normal dependency. Set `model.source: timm` to use any pretrained timm ImageNet model. Its mean/std, input size, and crop percentage are resolved from `timm.data.resolve_data_config`, then applied deterministically.

```yaml
model:
  source: timm
  name: convnext_tiny.fb_in22k_ft_in1k
  pretrained: true
  num_classes: 1000
```

## Library use

```python
from tnt_pytorch import Tent, collect_params, configure_model

model = configure_model(model)
params, names = collect_params(model)
optimizer = torch.optim.SGD(params, lr=2.5e-4, momentum=0.9)
adapted = Tent(model, optimizer)
logits = adapted(images)
adapted.reset()
```

Supported normalization layers: BatchNorm1d/2d/3d, SyncBatchNorm, LayerNorm, GroupNorm, InstanceNorm1d/2d/3d, and RMSNorm. Models without affine normalization parameters are rejected.

## Reproducibility

Dataset order is an explicit seeded index array (`sequential` or `shuffle`). DataLoader shuffling is not used. Every run writes `config.yaml`, `results.json`, and `metrics.csv`.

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

The original TENT code is MIT licensed; this refactor is Apache-2.0 and retains the original attribution in `NOTICE`.
