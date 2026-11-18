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

## How TENT behaves on newer architectures (experiments)

The experiment runner (`python -m tnt_pytorch.experiments`) studies **TENT as published**, with no
modifications, on the ImageNet-C weather subset (snow, frost, fog, brightness). On top of Tent it adds:

- **Norm** baseline (`adapt.method: norm`): BatchNorm statistics from the test batch, no gradient step.
  It is TENT's first half, so comparing it with TENT separates the effect of the statistics from the
  effect of the update.
- **Head fix** (`experiment.freeze_pooled_bn: true`; **off by default**, so every run is TENT as published):
  BatchNorm layers that see one value per image (BatchNorm after pooling, LeViT's two heads) keep their
  training statistics and are not trained. It's used only where TENT can't run without it: LeViT at batch
  size 1, where PyTorch raises an error. `scripts/plan.py` turns it on for those runs and labels them.
  The layers are found by a dry forward pass, not by name.
- **Per-run metrics**: accuracy, entropy (TENT's loss), collapse rate (share of predictions in the most
  common class) and mean confidence, plus per-image predictions in stream order (predicted class,
  entropy, confidence and the cross-entropy loss with the true label, which is for analysis only), from
  which the analysis scripts compute accuracy and entropy over the stream. `analysis/summarize.py` also
  computes macro precision, recall and F1, which the study does not report.
- **Confidence-shortcut log** (`experiment.track_norm`): the mean scale of the norm layer right before
  the classifier after every batch (on by default for the LayerNorm models).
- **Update-size log** (`experiment.log_gradients: true`, experiment 9): the gradient norm and the
  parameter change of every TENT update, recorded with optimizer hooks so `Tent` itself is untouched.
- A **cost profile** command (experiment 4): plain inference vs prediction latency vs the whole step,
  split into forward / loss / backward / optimizer step, and memory split into parameters, optimizer
  state and activations.
- A **BatchNorm statistics** command (experiment 7): per layer, how far the weather shifts the
  statistics and how noisy batches of 1, 4, 16, 64 images are, forward passes only.
- Diagnostic options: `experiment.frozen_prefixes` / `experiment.trainable_prefixes` (which layers TENT
  adapts) and `experiment.bn_source_prefixes` (stage swap). They were used for diagnostics recorded in
  `docs/findings.md` and are not part of the reported results.

Every config pins a timm checkpoint and uses seed 0, severity 5 and the 10,000-image test subset:

| Config | Model | Normalization |
|---|---|---|
| `cfgs/resnet50_weather.yaml` | `resnet50.tv_in1k` (baseline) | BatchNorm |
| `cfgs/levit_weather.yaml` | `levit_256.fb_dist_in1k` | BatchNorm (2 after pooling) |
| `cfgs/vitb_weather.yaml` | `vit_base_patch16_224.orig_in21k_ft_in1k` | LayerNorm |
| `cfgs/convnext_weather.yaml` | `convnext_large.fb_in22k_ft_in1k` (ConvNeXt-Large, 224 × 224) | LayerNorm |

The configs for MobileNetV2 and EdgeNeXt (`cfgs/mobilenetv2_weather.yaml`, `cfgs/edgenext_weather.yaml`) are
left from an earlier plan and are not used in the study.

`scripts/plan.py` prints every run for one model (see the script's docstring for what each one is). The
reported experiments are E1-E4 and E6-E9, plus the severity sweep E12 and the seed check E13 (see `docs/standard_protocol.md`).
E10, E11 and A are still printed by default but are not part of the reported results, so pass `--only`:

```bash
python scripts/plan.py --model levit --only E1,E2,E3,E4,E6,E7,E8,E9          # inspect the commands
python scripts/plan.py --model levit --only E1,E2,E3,E4,E6,E7,E8,E9 | bash   # run them
python scripts/plan.py --model levit --only E3 | bash
CUDA_VISIBLE_DEVICES=1 python scripts/plan.py --model levit --only E8,E9 | bash
```

### Vanilla ViT-B/16 on Apple Silicon

From `tnt-pytorch/`, install the macOS build and fetch ImageNet-C weather if it is missing.
The download is 12.8 GB, and the downloader also keeps the extracted files.

```bash
uv sync --locked --no-default-groups --group dev
uv run --no-sync tnt-pytorch download --root data
uv run --no-sync python scripts/plan.py --model vitb --only E1 \
    --set runtime.device=mps | bash -e
uv run --no-sync python scripts/plan.py --model vitb --only E2,E3,E4,E8,E9 \
    --set runtime.device=mps | bash -e
uv run --no-sync python analysis/summarize.py --models vitb
uv run --no-sync --with matplotlib python analysis/plots.py --models vitb
uv run --no-sync python analysis/qualitative.py --corruption fog \
    --source-dir outputs/vitb_e2_source --adapted-dir outputs/vitb_e2_tent
```

The main comparison uses batch 64 and the first 10,000 images of the seed-0 shuffle per severity-5 corruption.
The config uses BF16 autocast and one SGD update per batch with a learning rate of `0.00025` at batch 64.
The analysis uses 500-image stream windows for every model (the default). The first ViT-B results in
`docs/results/vitb_weather_mps.md` were summarized with 256-image windows.
Norm and no adaptation are equivalent on ViT-B/16, which has LayerNorm. Use the Mac timing to compare no adaptation and
TENT on that Mac. CUDA peak and activation memory measurements are unavailable on MPS.

If the severity-5 images are already extracted to a different root, pass `--set data.root=/path/to/data`
to the plan and `--data-root /path/to/data` to the failure-case script. Compare run manifests when claiming
that two runs used the same images in the same order.

A single run, profile or BatchNorm analysis:

```bash
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml \
    --set adapt.method=tent --set data.batch_size=4 --name levit_try
uv run --no-sync python -m tnt_pytorch.experiments profile --config cfgs/levit_weather.yaml \
    --set data.batch_size=1 --name levit_profile_bs1
uv run --no-sync python -m tnt_pytorch.experiments bnstats --config cfgs/levit_weather.yaml \
    --set data.num_examples=2048 --name levit_bnstats
```

Each run writes `metrics.csv`, `results.json` (including the model's size and normalization layers),
`config.yaml` and per-image predictions (`predictions/<corruption>_s<severity>.npz`); each profile writes
`profile.csv`/`profile.json`; the BatchNorm analysis writes `bn_stats.csv`. Then:

```bash
uv run --no-sync python analysis/summarize.py --outputs outputs      # all tables -> outputs/summary.md
uv run --no-sync --with matplotlib python analysis/plots.py --outputs outputs   # figures -> outputs/figures/
uv run --no-sync python analysis/qualitative.py --corruption fog --severity 5 \
    --source-dir outputs/levit_e2_source --adapted-dir outputs/levit_e2_tent   # failure cases (Figure 3)
```

Raw entropy vs loss without TENT (as Figure 2 of the TENT paper): one no-adaptation run per model at every
severity saves each image's entropy and cross-entropy loss (`loss` in the predictions files; it uses the
labels, for analysis only). `plots.py` then writes `raw_entropy_loss_sets.png` (one point per corruption and
severity, with Spearman's rank correlation) and `raw_entropy_loss_<model>.png` (every image):

```bash
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml \
    --name levit_raw_source --set adapt.method=source --set 'data.severities=[1,2,3,4,5]'
uv run --no-sync --with matplotlib python analysis/plots.py --models resnet50,levit,vitb
```

`--stream-window N` sets the window of the accuracy/entropy stream figure. The study uses the default of
500 images; a non-default value writes `e6_stream_w<N>.png` next to `e6_stream.png`.

## Reproducibility

Dataset order is an explicit seeded index array (`sequential` or `shuffle`); DataLoader shuffling is not used. Every config fixes `runtime.seed: 0` and `runtime.deterministic: true` (seeded Python/NumPy/PyTorch, deterministic cuDNN), and every run writes `config.yaml`, `results.json` and `metrics.csv`. Within one machine, reruns are identical; across GPUs, drivers or PyTorch builds, expect differences of about 0.1 accuracy points. Use the same `uv.lock` and CUDA group, and record the GPU with each result. For deterministic cuBLAS too, `export CUBLAS_WORKSPACE_CONFIG=:4096:8` before running.

## Tests

```bash
uv run --no-sync --with matplotlib pytest -q   # matplotlib only for the plotting test
uv run --no-sync ruff check .
uv run --no-sync ty check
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
