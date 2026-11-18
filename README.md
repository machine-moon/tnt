# How TENT Behaves on Newer Architectures

COMP 4102 final project. This project studies test-time adaptation under weather corruption.

## Overview

Image classifiers lose accuracy when conditions change, for example in snow or fog, and a deployed model usually can't be retrained. **Test-time adaptation** adjusts the model using only the unlabelled images it receives. **TENT** (Wang et al., ICLR 2021) is the classic method. It does two things:

1. **Norm:** BatchNorm uses each test batch's statistics instead of the training statistics.
2. **Entropy step:** one SGD step per batch updates only the normalization layers' scale and shift, minimizing prediction entropy:

```text
H(y_hat) = -sum_c p(y_hat_c) log p(y_hat_c)
```

TENT's ImageNet-C results come from **ResNet-50** only, a CNN in which every BatchNorm normalizes 2D feature maps. Newer architectures use normalization in ways the paper never tested. We run **TENT exactly as published, without modifications**, and ask:

> **How does TENT behave on architectures it was not evaluated on, and what causes the differences from its behaviour on ResNet-50?**

| | BatchNorm | LayerNorm |
|---|---|---|
| **CNN** | ResNet-50 (baseline, the model from TENT's paper) | ConvNeXt-Tiny (not yet run) |
| **Transformer** | LeViT-256 (BatchNorm on tokens, including inside attention) | ViT-B/16 (no batch statistics, so only the scale-and-shift update applies) |

**Data:** ImageNet-C weather corruptions (snow, frost, fog and brightness) at severity 5. We use pretrained timm checkpoints and train nothing. Every model and method sees the same seeded image order.

**Methods compared:** no adaptation, Norm (TENT's statistics without the gradient step, used as an ablation) and TENT.

### Experiments

Unless stated otherwise, every experiment uses severity 5, seed 0, batch 64 and the first 10,000 images of the seeded order per corruption.

| ID | Experiment | What varies |
|---|---|---|
| E1 | Correctness check | All three methods on a 2,048-image slice. Adaptation should beat no adaptation on snow, frost and fog |
| E2 | Main comparison | No adaptation, Norm and TENT. Also rerun on the full 50,000-image stream (ResNet-50 and LeViT) to compare with the paper |
| E3 | Batch-size sweep | Norm and TENT at batch 1, 2, 4, 16 and 64, with the learning rate scaled linearly |
| E4 | Cost profile | Each method at batch 1 and 64: time per batch, throughput and activation memory |
| E6 | Behaviour over the stream | No new runs. Accuracy and entropy in windows of 500 images, plus example images that TENT fixes or breaks |
| E7 | BatchNorm statistics | How far each corruption shifts the statistics of each layer (BatchNorm models only) |
| E8 | Learning-rate sensitivity | TENT at lr 1e-5 to 1e-3 (extended down to 1e-7 for LeViT) |
| E9 | Update size | Gradient norm and parameter change for every TENT step |
| E13 | Seed check | E2 with seeds 1 and 2, to estimate how much results vary between runs |
| Raw | Entropy vs loss without TENT | No adaptation at severities 1 to 5: does entropy track the true loss before any adaptation (as in Figure 2 of the TENT paper)? |

E12 (a severity sweep for Norm and TENT) is optional and has not been run. E10, E11 and A are still available in `scripts/plan.py`, and their records stay in [`docs/findings.md`](docs/findings.md), but they are not part of the reported results. E5 is unused because it held the TENT modifications, which we dropped.

LeViT needs a **head fix** at batch 1 only: its two BatchNorm layers after global pooling see one value per image, and PyTorch raises an error there. The fix keeps those two layers on their training statistics. It is off everywhere else, so every other run is TENT exactly as published.

### Metrics

| Group | Metrics |
|---|---|
| Accuracy | Top-1 accuracy (error is 100 minus accuracy, so we can compare with the paper), gain over no adaptation, gain over Norm |
| Behaviour of TENT | Mean prediction entropy (TENT's loss, with a maximum of ln 1000 ≈ 6.91) and **collapse rate**: the share of predictions that go to the single most common class (healthy is about 1% or less) |
| Over the stream | Accuracy (chunked) and entropy in windows of 500 images. These show when a failure starts, and whether TENT improves or degrades |
| Raw entropy vs loss | Mean entropy against mean cross-entropy loss for each corruption and severity, with Spearman's rank correlation, before any adaptation |
| Sensitivity | Accuracy against batch size (E3) and against learning rate (E8), and the gradient norm of each update (E9) |
| Cost | Time per batch with and without TENT, split into forward, backward and optimizer step, plus throughput and activation memory |
| Model size | Total parameters, and the number and share of parameters TENT adapts |
| Qualitative | Example images that adaptation fixes or breaks, from `analysis/qualitative.py` |

### Headline results (mean accuracy, batch 64, 10,000 images per corruption)

| Model | No adaptation | Norm | TENT | TENT vs Norm |
|---|---|---|---|---|
| ResNet-50 | 31.1% | 45.2% | 49.4% | +4.2 |
| LeViT-256 | 50.1% | 54.5% | 47.7% | **−6.8** |
| ViT-B/16 † | 46.9% | same as no adaptation | 54.2% | +7.3 vs no adaptation |
| ConvNeXt-Tiny | not yet run | | | |

† ViT-B/16 was run on an Apple M5 (MPS, bfloat16), while the other models ran on an RTX 3060 Ti, so its timings are not comparable. Its images are the same as ours: rerunning the unadapted model on our GPU matches its accuracy within 0.02 points per corruption. See [`docs/results/vitb_weather_mps.md`](docs/results/vitb_weather_mps.md).

Main findings so far:

- **The ResNet-50 baseline reproduces the paper.** On the full 50,000-image stream, TENT's error is within about 1 point of the paper on each of the four corruptions, and TENT's gain over Norm grows from +4.2 to +8.2 points.
- **Before adaptation, entropy tracks loss on every model.** Across the 20 corruption and severity splits, mean entropy and mean loss have a Spearman rank correlation of 1.00 (ResNet-50), 0.99 (LeViT) and 1.00 (ViT-B). TENT's objective is a sound signal at the start, including for LeViT on fog.
- **TENT fails on fog with LeViT-256.** Accuracy drops from 54.8% (Norm) to 26.7%, and entropy *rises* over the stream. The first fog gradient is about 12,800, compared with 1 to 2 on the other corruptions and about 6 on ResNet-50. Fog is stable only at learning rates of 1e-6 or lower, and at those rates TENT is no better than Norm. A longer stream does not help (24.4% on fog at 50,000 images).
- **TENT works on ViT-B/16 even without batch statistics.** It gains +7.3 points from the scale-and-shift update alone, most on fog (+12.8), and accuracy hardly changes with batch size.
- **Batch 1 fails on both BatchNorm models.** Accuracy drops to near chance, and LeViT predicts the same class 100% of the time. Below batch 64, Norm and TENT are within 0.4 points of each other, so the small-batch failure comes from the batch statistics, not from TENT's update.

The full experiment log with all numbers is in [`docs/findings.md`](docs/findings.md), and the list of experiments with their status is in [`docs/experiments_list.md`](docs/experiments_list.md).

## Repository layout

| Path | Contents |
|---|---|
| [`tnt-pytorch/`](tnt-pytorch/) | **Main project.** The TENT implementation, the experiment runner, configs for each model and the analysis scripts |
| `tnt-pytorch/src/tnt_pytorch/` | `tent.py` (TENT), `norm.py` (Norm), `experiments.py` (runner and cost profiling), `measure.py` (metrics), `bn_analysis.py` (E7), `bn_stats.py` (the batch-1 head fix), `data/` (ImageNet-C loader and download) |
| `tnt-pytorch/cfgs/` | One YAML config per model (`resnet50_`, `levit_` and `vitb_weather.yaml`, …) |
| `tnt-pytorch/scripts/plan.py` | Prints the command for every experiment run for one model |
| `tnt-pytorch/analysis/` | Summary tables (`summarize.py`), figures (`plots.py`) and example images (`qualitative.py`) |
| [`tnt-flax/`](tnt-flax/) | A minimal JAX/Flax port of TENT (not used for the experiments) |
| [`docs/`](docs/) | Findings log, experiment list, paper notes, report drafts and result tables (`docs/results/`) |

## How to run

These commands need [uv](https://docs.astral.sh/uv/). Run them from `tnt-pytorch/`.

```bash
cd tnt-pytorch

# Install (CPU by default; pick the CUDA group on a GPU machine)
uv sync
uv sync --no-default-groups --group cu130 --group dev   # CUDA 13

# Download ImageNet-C weather (~12.8 GB) into data/ImageNet-C/
uv run tnt-pytorch download --root data

# Quick TENT run on the default ResNet-50 config
uv run tnt-pytorch eval --config cfgs/imagenet_c_weather.yaml
uv run tnt-pytorch eval --config cfgs/imagenet_c_weather.yaml --method norm
uv run tnt-pytorch eval --config cfgs/imagenet_c_weather.yaml --method source

# Run the reported experiments for one model (resnet50, levit or vitb)
python scripts/plan.py --model levit --only E1,E2,E3,E4,E6,E7,E8,E9        # print the commands
python scripts/plan.py --model levit --only E1,E2,E3,E4,E6,E7,E8,E9 | bash
python scripts/plan.py --model levit --only E13 | bash                     # seed check

# Raw entropy vs loss without TENT (all severities, one run per model)
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml \
    --name levit_raw_source --set adapt.method=source --set 'data.severities=[1,2,3,4,5]'

# Build the summary tables and figures from outputs/
uv run --no-sync python analysis/summarize.py --models resnet50,levit,vitb
uv run --no-sync --with matplotlib python analysis/plots.py --models resnet50,levit,vitb
```

Without `--only`, `plan.py` also prints E10 and E11, which are not part of the reported results.

Each run writes its resolved config, `results.json`, `metrics.csv` and per-image predictions to `outputs/<run>/`. See [`tnt-pytorch/README.md`](tnt-pytorch/README.md) for every option, the Apple Silicon (MPS) instructions and how to use TENT as a library.

Run the tests with `uv run pytest`.

## Reproducibility

- Seed 0. The image order is an explicit seeded index array, so the DataLoader worker count cannot change it.
- Every timm checkpoint is pinned in its config. TENT uses the paper's ImageNet setting: SGD with momentum, lr 2.5e-4 at batch 64 (scaled linearly with batch size in E3), one step per batch, and a reset before each corruption. The paper does not state the momentum coefficient, and we use 0.9.
- All reported results come from a single seed. Across three seeds (E13), the standard deviation of mean accuracy is under 0.35 points for no adaptation, Norm and ResNet-50's TENT, but 6.9 points for LeViT's TENT (mean 42.4%, against 54.5% for Norm). The direction of the LeViT result holds, while the size of its drop depends on the seed.

## References

- D. Wang, E. Shelhamer, S. Liu, B. Olshausen, T. Darrell. **Tent: Fully Test-Time Adaptation by Entropy Minimization.** ICLR 2021. [arXiv:2006.10726](https://arxiv.org/abs/2006.10726). Our notes are in [`docs/tent-paper-notes.md`](docs/tent-paper-notes.md).
- D. Hendrycks, T. Dietterich. **Benchmarking Neural Network Robustness to Common Corruptions and Perturbations** (ImageNet-C). ICLR 2019.
- Models: ResNet-50 (He et al., 2016), LeViT (Graham et al., 2021), ViT (Dosovitskiy et al., 2021) and ConvNeXt (Liu et al., 2022), all loaded through [timm](https://github.com/huggingface/pytorch-image-models).

## License

Apache-2.0. The original TENT code is MIT licensed, and each project's `NOTICE` keeps its attribution.
