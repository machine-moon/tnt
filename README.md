# TENT under weather corruptions

COMP 4102 final project (Tarek, Ishar, Ashwin). We test **TENT** (test-time entropy minimization, Wang et al.,
ICLR 2021) on four image classifiers under the ImageNet-C weather corruptions. Every model runs both without and
with TENT, which lets us measure:

- how much TENT changes accuracy as the corruption gets more severe (Experiment 2), and
- whether a model's entropy, which needs no labels, tracks its loss, which does (Experiment 1). That is the
  property TENT relies on.

## Setup

| Setting | Value |
|---|---|
| Models | ResNet-50 (the model in the TENT paper), ViT-B, LeViT, ConvNeXt (Tiny or Large: still open) |
| Methods | Without TENT (pretrained model, no updates) and with TENT |
| Corruptions | Fog, brightness, snow, frost |
| Severities | 1-5 |
| Seeds | 46, 67, 1101 |
| Batch size | 64, as in the TENT paper's ImageNet setup |
| Learning rate | 0.00025, as in the TENT paper's ImageNet setup |

Run grid: 4 models × 2 methods × 3 seeds × 4 corruptions × 5 severities = 480 runs. Each run writes one
`trace.csv` (one row per batch: `step, acc, entropy, loss, time`), plus `best.pt` (the adapted model) with TENT.

## Results layout

Each person stores results under their own folder; every leaf folder is one run. Ashwin's runs (ResNet-50 and
LeViT) add a model level:

```text
ashwin-experiments/
|-- resnet50/  (same as levit/)
|-- levit/
|   |-- config.yaml, adapted_params.json
|   |-- without-tnt/seed-46/fog/severity-1/trace.csv ...
|   `-- with-tnt/seed-{46,67,1101}/{fog,brightness,snow,frost}/severity-{1..5}/{trace.csv,best.pt}
`-- figures/   F1-F8, T1-T2 (analysis/figures.py)
```

Ishar's ViT-B/16 runs (same grid, 50,000 images per split) are in [`ishar-experiments/`](ishar-experiments/), with
their report in [`ishar-experiments/report/summary.md`](ishar-experiments/report/summary.md).

## Repository layout

| Path | Contents |
|---|---|
| [`tnt-pytorch/`](tnt-pytorch/) | **Main project.** TENT, the experiment runner, one config per model and the figure script |
| `tnt-pytorch/src/tnt_pytorch/` | `tent.py` (TENT), `experiments.py` (the run grid and `trace.csv`), `evaluate.py` (batch loop), `models.py` (timm models), `data/` (ImageNet-C loader and download) |
| `tnt-pytorch/cfgs/` | `resnet50_`, `levit_`, `vitb_` and `convnext_weather.yaml` |
| `tnt-pytorch/analysis/figures.py` | Figures F1-F8 and tables T1-T2 from the traces |
| `tnt-pytorch/scripts/vitb_weather_grid.py`, `vitb_weather_report.py` | Ishar's ViT-B grid runner and report |
| [`ishar-experiments/`](ishar-experiments/) | ViT-B/16 traces, metrics and report |
| [`tnt-flax/`](tnt-flax/) | A minimal JAX/Flax port of TENT (not used for the experiments) |
| [`docs/`](docs/) | Paper notes and write-ups from the earlier study (before this experiment plan) |

## How to run

All commands are run from `tnt-pytorch/`.

1. **Requirements:** Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU with CUDA 12.6 or 13
   (an 8 GB card is enough for ResNet-50 and LeViT), and about 30 GB of disk for the dataset plus about 10 GB
   for the `best.pt` files of two models.
2. **Install:**
   ```bash
   uv sync --no-default-groups --group cu130 --group dev   # or --group cu126
   ```
   Then run every command with `uv run --no-sync` (otherwise uv reinstalls the CPU-only PyTorch).
3. **Data** (ImageNet-C weather, 12.8 GB, all five severities):
   ```bash
   uv run --no-sync tnt-pytorch download --root data
   ls data/ImageNet-C/fog      # 1 2 3 4 5
   ```
4. **Check:** `uv run --no-sync pytest -q`, then a quick subset run:
   ```bash
   uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml \
       --seeds 46 --corruptions fog --severities 5 --set data.num_examples=1024 --out ../scratch
   ```
5. **Run the grid** (120 runs per model; a rerun skips finished runs, so it resumes after an interruption):
   ```bash
   uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/resnet50_weather.yaml
   uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml
   ```
6. **Figures and tables:**
   ```bash
   uv run --no-sync --with matplotlib python analysis/figures.py
   ```

Options, the `trace.csv` format and how to add teammates' folders to the figures are in
[`tnt-pytorch/README.md`](tnt-pytorch/README.md).

## References

- D. Wang, E. Shelhamer, S. Liu, B. Olshausen, T. Darrell. **Tent: Fully Test-Time Adaptation by Entropy Minimization.** ICLR 2021. [arXiv:2006.10726](https://arxiv.org/abs/2006.10726). Notes: [`docs/tent-paper-notes.md`](docs/tent-paper-notes.md).
- D. Hendrycks, T. Dietterich. **Benchmarking Neural Network Robustness to Common Corruptions and Perturbations** (ImageNet-C). ICLR 2019.
- Models: ResNet-50 (He et al., 2016), LeViT (Graham et al., 2021), ViT (Dosovitskiy et al., 2021) and ConvNeXt (Liu et al., 2022), all loaded through [timm](https://github.com/huggingface/pytorch-image-models).

## License

Apache-2.0. The original TENT code is MIT licensed, and each project's `NOTICE` keeps its attribution.
