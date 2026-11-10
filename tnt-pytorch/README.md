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

## COME on edge models (experiments)

The experiment runner (`python -m tnt_pytorch.experiments`) adds, on top of Tent:

- **COME** (Zhang et al., ICLR 2025) as the adaptation loss: `experiment.objective: come`. Only the loss
  changes; the TENT procedure (normalization affine parameters, one SGD step per batch) is unchanged.
  Negative evidence is clamped to zero, a choice the paper does not specify.
- **Where BatchNorm statistics come from** (`experiment.bn_stats`): `batch` (TENT default), `source`
  (training statistics) or `ema` (running average over the stream, starting from the training statistics).
- **Pooled-BatchNorm fix** (`experiment.freeze_pooled_bn: true`, the default): BatchNorm layers that see
  one value per image (BatchNorm after pooling, e.g. LeViT's heads) keep their training statistics.
  Without it LeViT crashes at batch size 1 and collapses every head feature to ±1 at batch size 2.
  The layers are found by a dry forward pass, not by name.
- **Last layers only** (`experiment.trainable_prefixes`) and a **cost profile** command that splits
  time into forward / loss / backward / optimizer step and memory into parameters / optimizer state /
  activations, with operator and GPU-kernel counts.

One config per model, each with a pinned timm checkpoint:

| Config | Model | Normalization |
|---|---|---|
| `cfgs/levit_weather.yaml` | `levit_256.fb_dist_in1k` | BatchNorm (2 after pooling) |
| `cfgs/mobilevitv2_weather.yaml` | `mobilevitv2_100.cvnets_in1k` | BatchNorm + GroupNorm |
| `cfgs/edgenext_weather.yaml` | `edgenext_small.usi_in1k` | LayerNorm |
| `cfgs/resnet50_weather.yaml` | `resnet50.tv_in1k` | BatchNorm (baseline) |
| `cfgs/vitb_weather.yaml` | `vit_base_patch16_224.orig_in21k_ft_in1k` | LayerNorm (reproduction only) |

`scripts/plan.py` prints every run for one model (experiment IDs R1, I1, I2, M1, I3, I6):

```bash
python scripts/plan.py --model levit                 # inspect the commands
python scripts/plan.py --model levit | bash          # run them all
python scripts/plan.py --model resnet50 --only I2 | bash
CUDA_VISIBLE_DEVICES=1 python scripts/plan.py --model edgenext --only I1,I6 | bash
```

A single run or profile:

```bash
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml \
    --set data.batch_size=4 --set experiment.bn_stats=ema --name levit_try
uv run --no-sync python -m tnt_pytorch.experiments profile --config cfgs/levit_weather.yaml \
    --set data.batch_size=1 --set data.severities=[5] --name levit_profile_bs1
```

Each run writes `metrics.csv`, per-image predictions (`predictions/*.npz`), `layer_change.csv` and the
adapted normalization state (`adapted_state/*.pt`); each profile writes `profile.csv`/`profile.json`.
Then:

```bash
python analysis/summarize.py --outputs outputs        # all tables -> outputs/summary.md
uv run --no-sync --with matplotlib python analysis/plots.py --outputs outputs
python analysis/gradcam.py --corruption fog --severity 5 \
    --source-dir outputs/levit_i1_source --adapted-dir outputs/levit_i1_come
```

`summarize.py` also computes, from the saved predictions only, calibration error, a collapse check,
confidence-vs-correctness AUROC, per-corruption/per-class changes, and where in the network γ/β changed.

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

@inproceedings{zhang2025come,
  title={{COME}: Test-time Adaption by Conservatively Minimizing Entropy},
  author={Zhang, Qingyang and Bian, Yatao and Kong, Xinke and Zhao, Peilin and Zhang, Changqing},
  booktitle={International Conference on Learning Representations},
  year={2025},
  url={https://arxiv.org/abs/2410.10894}
}
```

The original TENT code is MIT licensed; this refactor is Apache-2.0 and retains the original attribution in `NOTICE`.
