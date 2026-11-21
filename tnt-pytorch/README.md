# tnt-pytorch

Tent — fully test-time adaptation by entropy minimization — for PyTorch, scoped to the **ImageNet-C weather** corruptions:

`snow`, `frost`, `fog`, `brightness`.

The model adapts on unlabeled target batches by minimizing prediction entropy. BatchNorm uses target batch statistics and source running statistics are discarded; only affine normalization parameters are updated.

The experiment runner implements the COMP 4102 TENT experiment plan: every model with and without TENT, seeds 46/67/1101, fog/brightness/snow/frost, severities 1-5, one `trace.csv` per run.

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

## Run the experiments

From `tnt-pytorch/`, one command per model runs its whole grid: without TENT and with TENT × seeds 46, 67, 1101 ×
fog, brightness, snow, frost × severities 1-5 = 120 runs, each on all 50,000 images of the split, at batch 64
and learning rate 0.00025 (the TENT paper's ImageNet setup):

```bash
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/resnet50_weather.yaml
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml
```

Every run starts from the pretrained weights. Without TENT the model is never updated; with TENT, BatchNorm uses
each test batch's statistics and the normalization layers' scale and shift are updated after every batch by
minimizing the batch's mean entropy. The order of the images is a permutation drawn from the run's seed.

Results go to `../ashwin-experiments/<model>/` (the repository root), in the plan's layout:

```text
ashwin-experiments/
|-- levit/
|   |-- config.yaml               resolved config of the grid
|   |-- adapted_params.json       parameters TENT updates: count and % of the model (table T1)
|   |-- without-tnt/seed-46/fog/severity-1/trace.csv
|   `-- with-tnt/seed-46/fog/severity-1/{trace.csv,best.pt}
`-- resnet50/ ...
```

`trace.csv` has one row per batch, appended after the batch (and its TENT update) finished:

| Column | Meaning |
|---|---|
| `step` | images processed before this batch: 0, 64, 128, ... |
| `acc` | accuracy on this batch (%) |
| `entropy` | mean Shannon entropy of the batch's softmax probabilities |
| `loss` | mean cross-entropy against the labels (logged only, never used to update) |
| `time` | UNIX time when the batch finished, with microseconds |

`best.pt` (with TENT only) is the model's state dict after adapting to the run's whole stream. Load it with
`tnt_pytorch.experiments.load_best(model, path)`, which first puts the model in TENT's configuration (TENT
drops BatchNorm's running statistics). It is about 98 MB for ResNet-50 and 73 MB for LeViT, so the 60 with-TENT
runs of a model take about 6 GB and 4.4 GB; set `--set experiment.save_best=false` to skip it. `*.pt` is in
`.gitignore`.

Useful options:

```bash
... run --config cfgs/levit_weather.yaml --dry-run                  # list every run and whether it is done
... run --config cfgs/levit_weather.yaml --seeds 46 --corruptions fog --severities 1,5
... run --config cfgs/levit_weather.yaml --methods without-tnt      # one method
... run --config cfgs/levit_weather.yaml --set data.root=D:/datasets --set runtime.device=cuda:1
... run --config cfgs/levit_weather.yaml --set data.num_examples=2048 --out ../scratch   # quick check
... run --config cfgs/levit_weather.yaml --overwrite                # redo finished runs
uv run --no-sync python -m tnt_pytorch.experiments params --config cfgs/levit_weather.yaml   # table T1
```

A run whose `trace.csv` exists is skipped, so rerunning the same command after an interruption resumes the grid.
While a run is going its trace is `trace.csv.partial`; it is renamed when the run finishes.

`cfgs/vitb_weather.yaml` and `cfgs/convnext_weather.yaml` run the other two models of the plan through the same
code (`convnext_large` for now; the plan has Tiny vs Large still open).

## Figures and tables

```bash
uv run --no-sync --with matplotlib python analysis/figures.py
# add teammates' folders (they have no model level, so point straight at them):
uv run --no-sync --with matplotlib python analysis/figures.py \
    --model resnet50=../ashwin-experiments/resnet50 --model levit=../ashwin-experiments/levit \
    --model vitb=../../ishar-experiments --model convnext=../../tarek-experiments
```

This writes to `../ashwin-experiments/figures/`: F1-F4 `entropy_vs_loss_<model>.png` (without TENT, one point
per corruption × severity, mean over seeds), F5-F8 `accuracy_<corruption>.png` (accuracy by severity, every model
with and without TENT, ± std over seeds), chunked accuracy and live entropy over the stream `stream_accuracy_<model>.png` / `stream_entropy_<model>.png`
(rows = corruptions, columns = severities; faint = per-batch mean across seeds, bold = trailing average over
`--smooth` batches, default 16; `--no-stream` skips them), T1 `adapted_params.md`, T2 `latency.md` (ms per batch from consecutive
`time` values), and the numbers behind them (`runs.csv`, `entropy_loss.csv`, `accuracy.csv`). Run-level averages
weight each batch by its size; a trace does not record its last batch's size, so it is taken as `--images`
(default 50,000) minus the last `step`; pass `--images` if the runs used a subset.

## Reproducibility

The image order is an explicit seeded index array, so the DataLoader worker count cannot change it. Every config
sets `runtime.deterministic: true` (seeded Python/NumPy/PyTorch, deterministic cuDNN). For deterministic cuBLAS
too, `export CUBLAS_WORKSPACE_CONFIG=:4096:8` before running.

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

## Tests

```bash
uv run --no-sync pytest -q
uv run --no-sync ruff check .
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
