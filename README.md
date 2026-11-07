# tnt-pytorch

TENT (test-time entropy minimization) for PyTorch, scoped to the **ImageNet-C weather**
corruptions `snow`, `frost`, `fog`, and `brightness`. The model adapts on unlabeled test
batches: BatchNorm statistics are estimated on the target batch and only affine
normalization parameters are updated.

This branch is a single root-level project. The former Flax/JAX implementation was
removed; the pinned environment targets CUDA 12.4 (driver 550) and also runs on CPU.

## Environment

```bash
uv sync          # torch 2.6.0+cu124, torchvision 0.21.0+cu124, timm, safetensors
uv run tnt-pytorch info
```

The CUDA group is the default. For CPU-only environments:

```bash
uv sync --no-default-groups --group cpu --group dev
```

## Data

The reader accepts the official JPEG layout and the packed `.npy` layout:

```text
data/<corruption>/<severity>/<wnid>/*.JPEG
data/<corruption>.npy + labels.npy
```

Only weather corruptions are accepted. Download the official archive with resumable
parallel range requests:

```bash
uv run tnt-pytorch download --root data --workers 12
```

`weather.tar` is ~12 GiB and extracts to 50,000 images per corruption/severity. The
archive is not committed. `data/README.md` documents the layout.

For repeated runs we pack a fixed stratified 5,000-image subset per cell into mmap-friendly
npy arrays (about 14 GiB):

```bash
uv run python scripts/build_cache.py --source data --output /tmp/opencode/imagenet-c-weather-npy --examples 5000
ln -sfn /tmp/opencode/imagenet-c-weather-npy data-cache
```

`data-cache/` is gitignored. The cached slice is an evenly spaced deterministic subset of
the sorted 50,000-image cell: 5,000 images per cell, five per class. The large-model tier
draws 1,000 images per cell from that cache (one per class); seeds shuffle the fixed subset
rather than resampling it.

## Frozen weights

Pretrained weights are converted once to safetensors and verified by SHA-256:

```bash
uv run python scripts/freeze_weights.py \
  --source torchvision --name resnet50 --weights IMAGENET1K_V1 \
  --output weights/resnet50_imagenet1k_v1.safetensors

uv run python scripts/freeze_weights.py \
  --source timm --name convnext_large.fb_in22k_ft_in1k_384 \
  --output weights/convnext_large_fb_in22k_ft_in1k_384.safetensors

uv run python scripts/freeze_weights.py \
  --source timm --name resnetrs420.tf_in1k \
  --output weights/resnetrs420_tf_in1k.safetensors
```

The `.json` sidecars record the digest, parameter count, input size, and creation
environment. Weight files are gitignored; the metadata is kept with the run artifacts.

## Experiments

Configs:

- `cfgs/resnet50_weather.yaml` — torchvision ResNet-50 (BatchNorm, 25.6M).
- `cfgs/convnext_large_weather.yaml` — timm ConvNeXt-Large (LayerNorm, 198M).
- `cfgs/resnetrs420_weather.yaml` — timm ResNet-RS-420 (BatchNorm, 192M).
- `cfgs/convnext_tiny_weather.yaml` — legacy ConvNeXt-Tiny reference (LayerNorm, 28M).
- `cfgs/convnextv2_huge_weather.yaml` — timm ConvNeXtV2-Huge (LayerNorm, 660M), the TPU
  study model: native 384, BS=64, Adam LR 2.5e-4, the full 50,000-image cells.

`norm` is a BatchNorm-only baseline. It is a no-op on ConvNeXt models, so the report runs
only `source` and `tent` for ConvNeXt-Large; the suite remains generic and will run
whatever `METHODS` lists.

The suite uses `data-cache` when it exists and falls back to `data` otherwise. Override the
choice explicitly with `DATA_ROOT=/path/to/root`.

Run one condition:

```bash
uv run tnt-pytorch eval --config cfgs/resnet50_weather.yaml --method tent --seed 46
uv run tnt-pytorch eval --config cfgs/convnext_large_weather.yaml --method source --seed 2004
uv run tnt-pytorch eval --config cfgs/resnetrs420_weather.yaml --method tent --seed 1867
```

Run the seeded suite (models × methods × seeds), with the resource monitor wrapping each
process:

```bash
TIER=main SEEDS="46 2004 1867" scripts/run_experiments.sh
```

`TIER` selects `smoke` (200 images/cell), `main` (1,000; the large-model tier), or `full`
(all 50,000; requires the JPEG root, not the packed cache). Runs are resumable: `--resume` skips completed cells
recorded in `metrics.jsonl`.

Useful overrides:

```bash
--device cpu --seed 0 --max-batches 2 --num-examples 128 --data-root data \
--num-workers 0 --output-dir runs/pilot
```

TENT runs use `num_workers: 0`. The host has a 64 MiB `/dev/shm`, smaller than the
shared-memory footprint of two prefetched 224×224 batches; forked workers therefore die
with a bus error during adaptation. The packed npy cache makes the single-process loader
fast enough, and the suite keeps one setting for comparability.

## Metrics and artifacts

Each run directory contains:

- `config.yaml` — fully resolved configuration.
- `metrics.jsonl` — resumable per-cell journal, one JSON object per line.
- `batches.jsonl` — per-batch accuracy, loss, entropy, and GPU compute time.
- `metrics.csv` — wide per-cell table.
- `results.json` — run metadata, all cells, mean error, severity-5 mean error, adapted
  parameter share.

Accuracy is the primary metric. `MetricAccumulator` builds a 1000×1000 confusion matrix
and reports accuracy, error, top-5 accuracy, macro/weighted precision, recall and F1, mean
loss, and mean predictive entropy. F1 is reported alongside accuracy because accuracy alone
can hide class-asymmetric damage. The per-batch journal adds live entropy, chunked
accuracy, adapted parameter share, and measured inference time.

Aggregate the runs and regenerate the LaTeX table:

```bash
uv run python scripts/aggregate.py --runs runs/main --output runs/main/tables
uv run python scripts/fill_report.py
```

This writes seed-level, per-corruption, per-severity, and aggregate CSVs; raw source
entropy/loss scatter data; live-entropy and chunked-accuracy series; the efficiency table;
and the `figure_*.csv` inputs used by `latext/diagrams/`. `fill_report.py` copies the
headline accuracy and error values into the report macros so the prose cannot drift from
the artifacts.

## Study results

Current headline — the TPU v4 study (ConvNeXtV2-Huge, full 50,000-image weather cells,
seeds 46/67/1101, mean over severities 1--5 and all four corruptions; accuracy primary):

| Method | Accuracy (%) | Sev-5 accuracy (%) | Error (%) | F1 (weighted) | Entropy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source | 80.2 | 76.1 | 19.8 | 0.801 | 1.347 |
| TENT | **84.6** | **82.6** | **15.4** | **0.843** | 0.226 |

TENT gains +4.4 points mean accuracy and +6.6 points at severity 5 by adapting
0.017% of parameters (LayerNorm affines), at +161% inference latency. The deliverable
traces are in `tarek-experiments/`; the report tables regenerate via
`uv run python scripts/tarek_report.py`.

Pilot study (GTX 1080, fixed 1,000-image subset per corruption/severity, mean over
severities 1--5 and seeds 46/2004/1867; accuracy primary):

| Model | Method | Accuracy (%) | Sev-5 accuracy (%) | Error (%) | F1 (weighted) |
| --- | --- | ---: | ---: | ---: | ---: |
| ResNet-50 | Source | 44.7 | 29.8 | 55.3 | 0.390 |
| ResNet-50 | BN adaptation | 51.3 | 41.3 | 48.7 | 0.450 |
| ResNet-50 | TENT | **52.6** | **43.1** | **47.4** | **0.462** |
| ConvNeXt-Large | Source | 73.7 | 66.5 | 26.3 | 0.685 |
| ConvNeXt-Large | TENT | **74.9** | **69.5** | **25.1** | **0.697** |
| ResNet-RS-420 | Source | 58.5 | 46.4 | 41.5 | 0.527 |
| ResNet-RS-420 | BN adaptation | 56.6 | 49.0 | 43.4 | 0.503 |
| ResNet-RS-420 | TENT | **59.1** | **52.4** | **40.9** | 0.526 |

TENT improves mean accuracy and severity-5 accuracy on all three backbones. The gain is
largest on the weakest source (ResNet-50) and much smaller on the two large models. It
changes 0.03--0.21% of parameters but costs about 2.6--2.8x the source inference time.
ResNet-50 uses batch size 16 rather than the paper's 64; this weakens BN adaptation
relative to the published weather-only 43.8% anchor, while source accuracy stays close
to 53.9%.
The earlier 5,000-image ConvNeXt-Tiny experiment collapsed on high-severity frost; the
larger ConvNeXt-Large does not, which is why the report treats backbone scale as part of
the result rather than a detail.

## TPU deployment (TorchTPU)

The current study runs ConvNeXtV2-Huge on a Cloud TPU v4-32 (4 hosts × 4 chips) with
TorchTPU, 16 single-cell jobs at a time. From the repository root:

```bash
scripts/tpu/status.sh          # fleet health: node state, disk, memory, progress
scripts/tpu/deploy.sh          # stage code + frozen weights, build venv, fetch data
scripts/tpu/launch.sh          # start the per-host schedulers
scripts/tpu/collect.sh         # pull artifacts into runs/tpu/jobs
uv run python scripts/build_tarek_experiments.py   # build + verify tarek-experiments/
```

Each host binds one process per chip via `TPU_VISIBLE_DEVICES`. Jobs are single
(corruption, severity) cells, so a crash costs one cell; the scheduler retries once and
refuses new jobs below 10 GiB free disk. `tarek-experiments/` contains the deliverable
traces: per-batch `Trace.csv` for TENT runs (`step,acc,entropy,loss,time`), summary
`Trace.csv` + per-batch `batches.csv` for source runs, and a cross-cell `summary.csv`.
`docs/reproducibility.md` records the full protocol.

## Monitoring

Each suite command runs under `scripts/run_guarded.sh`, which starts
`scripts/monitor.py`. The monitor logs GPU utilization, memory, temperature, power, RAM,
disk, and load average to CSV and terminates the child if a threshold is exceeded
(7,600 MiB GPU memory, 86 °C, 6 GiB available RAM, 15 GiB free disk). Thresholds can be
adjusted on the monitor command line.

## Report

The short academic report is `latext/short_report/main.tex`; diagrams are in
`latext/diagrams/`. Compile from the report directory so relative data paths resolve:

```bash
cd latext/short_report
pdflatex main.tex
pdflatex main.tex
```

`docs/tta-baselines.md` records the verified published anchors and the protocol rules for
comparing them with this study.

## Source layout

The package is split by responsibility: `cli/`, `config/`, `data/`, `models/`,
`adaptation/`, `evaluation/`, `reporting/`, and `device/`. See
`docs/source-layout.md` for the module map, runtime flow, extension contracts, and
where to add a model, method, metric, or figure. Contributor setup and checks are in
`CONTRIBUTING.md`. The top-level `evaluate.py` and
`tent.py` modules are thin compatibility re-exports.

## Tests

```bash
uv run pytest -q
uv run ruff check .
uv run ty check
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

The original TENT code is MIT licensed; this refactor is Apache-2.0 and retains the
original attribution in `NOTICE`.
