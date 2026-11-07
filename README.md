# Learning at Test Time, Not Train Time

tnt implements test-time adaptation by entropy minimization ([TENT][tent]) for PyTorch, evaluated
on the ImageNet-C weather corruptions with four pretrained image classifiers.

TENT updates the scale and shift parameters of a model's normalization layers online, one gradient
step per unlabeled test batch. The original method adapts BatchNorm only; tnt also adapts LayerNorm.

## Models

| Profile | Model | timm weights |
| --- | --- | --- |
| `resnet` | ResNet-50 | `resnet50.tv_in1k` |
| `levit` | LeViT-256 | `levit_256.fb_dist_in1k` |
| `vit` | ViT-B/16 | `vit_base_patch16_224.orig_in21k_ft_in1k` |
| `cnn` | ConvNeXt V2-H | `convnextv2_huge.fcmae_ft_in22k_in1k_384` |

Each profile runs 120 cells: 2 methods (source, TENT) × 3 seeds (46, 67, 1101) × 4 corruptions
(fog, brightness, snow, frost) × 5 severities. A cell streams all 50,000 images in a seeded random
order, in batches of 64, with a learning rate of 2.5e-4.

## Usage

These steps replicate one profile from a fresh clone. They need Linux with `git`, `curl`,
`md5sum`, and `tar`, and [uv](https://docs.astral.sh/uv/); uv installs Python 3.14 if it is
missing. The dataset needs 26 GB of free disk space while it downloads and 13 GB afterwards; the
weights need 3 GB.

### 1. Install

```bash
cd tnt
uv sync --no-default-groups --group cu126
source .venv/bin/activate
```

The `uv sync` line above is for an NVIDIA GPU. Use the line for your hardware, and pass its device
to `tnt run` in step 3:

| Hardware | Install | Device |
| --- | --- | --- |
| NVIDIA GPU, driver for CUDA 12.6 or later | `uv sync --no-default-groups --group cu126` | `cuda` |
| NVIDIA GPU, driver for CUDA 13.0 or later | `uv sync --no-default-groups --group cu130` | `cuda` |
| Cloud TPU | `uv sync --no-default-groups --group tpu` | `tpu` |
| CPU only (very slow) | `uv sync` | `cpu` |

Run `tnt` from the activated environment, as in the steps below. Do not use `uv run tnt` after a
GPU or TPU install: `uv run` re-syncs the default CPU group and replaces the installed PyTorch.

### 2. Download the data and weights

```bash
data/download.sh       # ImageNet-C weather: 12.8 GB from Zenodo into data/
tnt weights --fetch    # model weights: about 3 GB from the Hugging Face Hub into weights/
```

The download is checked against its MD5 digest; if it is interrupted, rerun the script and it
resumes. It leaves `data/fog`, `data/brightness`, `data/snow`, and `data/frost`, each with
severities `1` to `5`. The weights are checked against their SHA-256 digests; `tnt weights`
without `--fetch` checks them again.

### 3. Run

The repository already contains complete results in `experiments/<profile>/`, and `tnt run` runs
only the cells missing from its output directory. Write a replication to a new directory with
`--output`:

```bash
tnt run resnet --device cuda --output runs/resnet
```

Run it from the repository root, since the data path defaults to `data/`. If the run stops,
rerun the same command; finished cells are skipped. `tnt status resnet --output runs/resnet`
lists the cells still missing. When all 120 cells are done, `tnt run` writes the tables to
`runs/resnet/tables/`.

### Commands

| Command | Purpose |
| --- | --- |
| `tnt run PROFILE [--device D] [--output DIR] [--data DIR]` | Run the cells missing from `DIR` (default `experiments/PROFILE`), then write its tables. `D` is `auto` (default), `cpu`, `mps`, `cuda[:N]`, or `tpu[:N]`. |
| `tnt status PROFILE [--output DIR]` | List the missing cells; exit 1 if any. |
| `tnt report DIR` | Rewrite the tables in `DIR/tables/` from `DIR/summary.csv`. |
| `tnt weights [--fetch]` | Check every profile's weights; with `--fetch`, download missing ones first. |

## Output

```text
experiments/<profile>/
  summary.csv                                  one row per finished cell
  With-tnt/seed-S/<corruption>/severity-V/
    Trace.csv                                  step, acc, entropy, loss, time per batch
  Without-tnt/seed-S/<corruption>/severity-V/
    Trace.csv                                  acc, entropy_avg, time for the whole cell
    batches.csv                                step, acc, entropy, loss per batch
  tables/                                      aggregate and figure tables (CSV)
```

Accuracy is a fraction and entropy is in nats. A cell counts as complete once its row is in
`summary.csv`, so an interrupted run resumes where it stopped.

## Results

Top-1 accuracy (%) on a Cloud TPU v4-32 with TorchTPU. Each corruption column averages severities
1 to 5; the severity 5 column averages the four corruptions at severity 5; the mean column
averages all 20 cells. Every value is the mean over the three seeds.

| Model | Method | Fog | Brightness | Snow | Frost | Severity 5 | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | source | 45.4 | 68.0 | 32.2 | 37.9 | 30.7 | 45.9 |
| | TENT | 65.1 | 71.5 | 54.3 | 51.8 | 53.3 | 60.7 |
| LeViT-256 | source | 63.6 | 75.8 | 52.2 | 53.0 | 50.0 | 61.1 |
| | TENT | 33.0 | 75.9 | 51.9 | 59.3 | 35.5 | 55.0 |
| ViT-B/16 | source | 56.7 | 75.2 | 53.2 | 55.4 | 46.8 | 60.1 |
| | TENT | 68.1 | 78.0 | 46.0 | 62.5 | 51.1 | 63.7 |
| ConvNeXt V2-H | source | 80.4 | 84.1 | 79.0 | 77.3 | 76.1 | 80.2 |
| | TENT | 84.8 | 86.6 | 83.9 | 82.9 | 82.6 | 84.6 |

Per-cell results are in `experiments/<profile>/summary.csv`.

## License

Apache License 2.0. tnt includes code derived from the TENT reference implementation, which is
MIT licensed; see `NOTICE`.

## Citation

```bibtex
@software{tnt2026,
  author  = {Ghura, Ishar and Ibrahim, Tarek and Srirankan, Ashwin},
  title   = {tnt: Learning at Test Time, Not Train Time},
  year    = {2026},
  version = {0.2.0},
}
```
