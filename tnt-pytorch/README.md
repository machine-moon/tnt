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

## Optimizing TENT for edge devices (experiments)

The experiment runner (`python -m tnt_pytorch.experiments`) implements the plan in
`project_plan_TENT_only.md` (section 8). On top of Tent it adds:

- **Norm** baseline (`adapt.method: norm`): BatchNorm statistics from the test batch, no gradient step.
  It separates the effect of the statistics from the effect of the update.
- **Modification 1, blended BatchNorm statistics** (`experiment.bn_stats: blend`,
  `experiment.bn_blend_alpha`): each BatchNorm layer normalizes with
  `alpha * training + (1 - alpha) * batch` statistics (Schneider et al., NeurIPS 2020). The batch part
  stays in the autograd graph, as in a train-mode BatchNorm; `alpha = 0` is plain TENT (exactly: it uses
  the native layer) and `alpha = 1` is `bn_stats: source`.
- **Modification 2, update every k batches** (`experiment.adapt_every: k`): the full TENT step on 1
  batch in every k, prediction only on the others.
- **Modified TENT**: both together, with alpha and k chosen on a separate **tuning subset**
  (`data.skip_examples: 10000`, `data.num_examples: 2000`) by `scripts/choose_modified.py`, so the final
  settings are never tuned on the 10,000 test images.
- **Head fix** (`experiment.freeze_pooled_bn: true`, the default): BatchNorm layers that see one value
  per image (BatchNorm after pooling, LeViT's two heads) keep their training statistics and are not
  trained. Without it LeViT crashes at batch size 1 and collapses every head feature to ±1 at batch 2.
  The layers are found by a dry forward pass, not by name.
- **Collapse rate** (share of predictions in the most common class) and mean confidence in every run,
  and the **confidence-shortcut log** (`experiment.track_norm`): the mean scale of the norm layer right
  before the classifier after every batch (on by default for EdgeNeXt's `head.norm`).
- A **cost profile** command (experiment 4): plain inference vs prediction latency vs the whole step,
  split into forward / loss / backward / optimizer step, and memory split into parameters, optimizer
  state and activations.
- A **BatchNorm statistics** command (experiment 7): per layer, how far the weather shifts the
  statistics and how noisy batches of 1, 4, 16, 64 images are, forward passes only.
- Optional (plan section 8A, Option B): `experiment.bn_source_prefixes` (stage swap) and
  `experiment.trainable_prefixes` / `experiment.frozen_prefixes` (which layers to adapt).

One config per model, each with a pinned timm checkpoint (severity 5, the 10,000-image test subset):

| Config | Model | Normalization | Role |
|---|---|---|---|
| `cfgs/levit_weather.yaml` | `levit_256.fb_dist_in1k` | BatchNorm (2 after pooling) | edge model studied |
| `cfgs/mobilenetv2_weather.yaml` | `mobilenetv2_100.ra_in1k` | BatchNorm | edge CNN |
| `cfgs/edgenext_weather.yaml` | `edgenext_small.usi_in1k` | LayerNorm | edge LayerNorm control |
| `cfgs/vitb_weather.yaml` | `vit_base_patch16_224.orig_in21k_ft_in1k` | LayerNorm | optional (Option A) |

`scripts/plan.py` prints every run for one model (experiment IDs E1-E7, plus the optional B):

```bash
python scripts/plan.py --model levit                 # inspect the commands
python scripts/plan.py --model levit | bash          # run the core experiments
python scripts/plan.py --model mobilenetv2 --only E3 | bash
CUDA_VISIBLE_DEVICES=1 python scripts/plan.py --model edgenext --only E2,E3 | bash
# after E5C (tuning subset): pick alpha and k, then add the Modified TENT runs
python scripts/choose_modified.py --model levit
python scripts/plan.py --model levit --only E2,E3,E4 --modified-only --modified-alpha 0.9 --modified-k 5 | bash
```

A single run, profile or BatchNorm analysis:

```bash
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml \
    --set data.batch_size=4 --set experiment.bn_stats=blend --set experiment.bn_blend_alpha=0.9 --name levit_try
uv run --no-sync python -m tnt_pytorch.experiments profile --config cfgs/levit_weather.yaml \
    --set data.batch_size=1 --name levit_profile_bs1
uv run --no-sync python -m tnt_pytorch.experiments bnstats --config cfgs/levit_weather.yaml \
    --set data.num_examples=2048 --name levit_bnstats
```

Each run writes `metrics.csv`, `results.json`, `config.yaml` and per-image predictions
(`predictions/<corruption>_s<severity>.npz`); each profile writes `profile.csv`/`profile.json`; the
BatchNorm analysis writes `bn_stats.csv`. Then:

```bash
python analysis/summarize.py --outputs outputs        # all tables -> outputs/summary.md
uv run --no-sync --with matplotlib python analysis/plots.py --outputs outputs
python analysis/qualitative.py --corruption fog --severity 5 \
    --source-dir outputs/levit_e2_source --adapted-dir outputs/levit_e2_tent   # failure cases (Figure 3)
```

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

@inproceedings{schneider2020improving,
  title={Improving robustness against common corruptions by covariate shift adaptation},
  author={Schneider, Steffen and Rusak, Evgenia and Eck, Luisa and Bringmann, Oliver and Brendel, Wieland and Bethge, Matthias},
  booktitle={Advances in Neural Information Processing Systems},
  year={2020}
}
```

The original TENT code is MIT licensed; this refactor is Apache-2.0 and retains the original attribution in `NOTICE`.
