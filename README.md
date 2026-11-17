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

The models form a 2×2 grid, so each pair of models isolates one factor:

| | BatchNorm | LayerNorm |
|---|---|---|
| **CNN** | ResNet-50 (baseline, the model from TENT's paper) | ConvNeXt-Tiny |
| **Transformer** | LeViT-256 (BatchNorm on tokens and after pooling) | ViT-B/16 (only the scale-and-shift update applies) |

**Data:** ImageNet-C weather corruptions (snow, frost, fog and brightness) at severity 5. We use pretrained timm checkpoints and train nothing. Every model and method sees the same seeded image order.

**Methods compared:** no adaptation, Norm (TENT's statistics without the gradient step, used as an ablation) and TENT.

### What's new in these architectures

Each experiment targets one or more of these mechanisms, none of which appear in ResNet-50:

| ID | Mechanism | Model | Why it might change TENT |
|---|---|---|---|
| M1 | BatchNorm on token sequences, including the q/k/v projections | LeViT | Statistics are pooled over batch × tokens, and rescaling q and k changes the attention logits |
| M2 | BatchNorm after global pooling (one value per image) | LeViT heads | Crashes at batch 1, and gives ±1 features at batch 2 |
| M3 | LayerNorm instead of BatchNorm | ConvNeXt, ViT-B | There are no batch statistics, so only the entropy update remains |
| M4 | A final norm right before the classifier | ConvNeXt, ViT-B | TENT can lower entropy by inflating that layer's scale, a "confidence shortcut" that doesn't improve the features |
| M5 | Two averaged classifier heads | LeViT | TENT's loss is computed on the averaged logits |
| M6 | Small batches | All | Batch statistics get noisy, and later work reports TENT failing at batch 1 |

### Experiments

Unless stated otherwise, every experiment uses severity 5, seed 0 and the first 10,000 images of the seeded order per corruption.

| ID | Experiment | What varies |
|---|---|---|
| E1 | Correctness check | All three methods at batch 64 on a 2,048-image slice. Adaptation should beat no adaptation on snow, frost and fog |
| E2 | Main comparison | No adaptation, Norm and TENT at batch 64. Also rerun on the full 50,000-image stream to compare with the paper |
| E3 | Batch-size sweep | Norm and TENT at batch 1, 2, 4, 16 and 64, with the learning rate scaled linearly |
| E4 | Cost profile | Each method at batch 1 and 64: latency, throughput and memory |
| E6 | Failure cases | No new runs. Accuracy, entropy and collapse over the stream, plus example images that TENT got wrong |
| E7 | BatchNorm statistics | How far each corruption shifts the statistics of each layer, and how noisy they are at batch 1, 4, 16 and 64 |
| E8 | Learning-rate sensitivity | TENT at lr 1e-5 to 1e-3 (extended down to 1e-7 for LeViT) |
| E9 | Update size | Gradient norm and parameter change for every TENT step |
| E10 | Head-fix ablation (LeViT) | Keeps the BatchNorm layers after pooling on their training statistics, at batch 2 to 64 |
| E11 | Confidence-shortcut test | TENT with the final norm frozen, compared with plain TENT (M4) |
| A | Which layers matter | Adapts only one stage, or all but one stage (used to find the cause of LeViT's fog failure) |
| E12, E13 | Optional | Severity sweep (1 to 4) and seed repeats (seeds 1 and 2) |

E5 is unused because it held the TENT modifications, which we dropped.

LeViT needs a **head fix** at batch 1 only, because otherwise PyTorch raises an error there. It is off everywhere else, so every other run is TENT exactly as published.

### Metrics

| Group | Metrics |
|---|---|
| Accuracy | Top-1 accuracy (error is 100 minus accuracy, so we can compare with the paper), gain over no adaptation, gain over Norm |
| Per class | Macro precision, recall and F1. Precision falls when predictions pile onto a few classes |
| Behaviour of TENT | Mean prediction entropy (TENT's loss, with a maximum of ln 1000 ≈ 6.91), mean confidence, and **collapse rate**: the share of predictions that go to the single most common class (healthy is about 1% or less) |
| Over the stream | Accuracy, entropy and collapse in windows of 500 images (256 for ViT-B). These show when a failure starts, and whether TENT improves or degrades |
| Cost | Plain inference time and time with TENT, split into forward, backward and optimizer step, plus the p95 latency, throughput (images/s) and peak and activation memory |
| Model size | Total parameters, number and share of parameters TENT adapts, and number and type of normalization layers |
| Diagnostics | BatchNorm statistic shift and noise for each layer (E7), gradient and update norms for each step (E9), and the final-norm scale over the stream (M4) |
| Qualitative | Contact sheets of images that adaptation fixes, breaks or leaves wrong, from `analysis/qualitative.py` |

### Headline results (mean accuracy, batch 64, 10,000 images per corruption)

| Model | No adaptation | Norm | TENT | TENT vs Norm |
|---|---|---|---|---|
| ResNet-50 | 31.1% | 45.2% | 49.4% | +4.2 |
| LeViT-256 | 50.1% | 54.5% | 47.7% | **−6.8** |
| ViT-B/16 † | 46.9% | same as no adaptation | 54.2% | +7.3 vs no adaptation |
| ConvNeXt-Tiny | in progress | | | |

† ViT-B/16 was run on Apple M5 (MPS) from an ImageNet-C mirror, while the other models ran on an RTX 3060 Ti. See [`docs/results/vitb_weather_mps.md`](docs/results/vitb_weather_mps.md).

Main findings so far:

- **The ResNet-50 baseline reproduces the paper.** On the full 50,000-image stream, TENT's error is within 1 point of the paper on all four corruptions.
- **TENT fails on fog with LeViT-256.** Accuracy drops from 54.8% (Norm) to 26.7%, and entropy *rises* over the stream. The first fog gradient is about 12,800, compared with about 6 on ResNet-50. Fog is stable only at learning rates of 1e-6 or lower, and at those rates TENT is no better than Norm. The damage comes from updating the early and middle layers.
- **TENT works on ViT-B/16 even without batch statistics.** It gains +7.3 points from the scale-and-shift update alone, and accuracy hardly changes with batch size. However, at lr 1e-3 the snow predictions collapse onto a few classes.
- **Batch 1 fails on both BatchNorm models.** Accuracy drops to near chance, and LeViT predicts the same class 100% of the time.

The full experiment log with all numbers is in [`docs/findings.md`](docs/findings.md), and the plan is in [`docs/project_plan_TENT_only.md`](docs/project_plan_TENT_only.md).

## Repository layout

| Path | Contents |
|---|---|
| [`tnt-pytorch/`](tnt-pytorch/) | **Main project.** The TENT implementation, the experiment runner, configs for each model and the analysis scripts |
| `tnt-pytorch/src/tnt_pytorch/` | `tent.py` (TENT), `experiments.py` (runner, metrics and cost profiling), `bn_stats.py` (E7), `data/` (ImageNet-C loader and download) |
| `tnt-pytorch/cfgs/` | One YAML config per model (`resnet50_`, `levit_` and `vitb_weather.yaml`, …) |
| `tnt-pytorch/scripts/plan.py` | Prints the command for every experiment run for one model |
| `tnt-pytorch/analysis/` | Summary tables, plots, qualitative failure images and gradient analysis |
| [`tnt-flax/`](tnt-flax/) | A minimal JAX/Flax port of TENT (not used for the experiments) |
| [`docs/`](docs/) | The project plan, findings log, paper notes and result tables (`docs/results/`) |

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

# Run the experiments for one model (resnet50, levit or vitb)
python scripts/plan.py --model levit                # print the commands
python scripts/plan.py --model levit | bash          # run all core experiments
python scripts/plan.py --model levit --only E2,E3 | bash

# Build the summary tables and figures from outputs/
uv run --no-sync python analysis/summarize.py --models resnet50,levit
uv run --no-sync --with matplotlib python analysis/plots.py --models resnet50,levit
```

Each run writes its resolved config, `results.json`, `metrics.csv` and per-image predictions to `outputs/<run>/`. See [`tnt-pytorch/README.md`](tnt-pytorch/README.md) for every option, the Apple Silicon (MPS) instructions and how to use TENT as a library.

Run the tests with `uv run pytest`.

## Reproducibility

- Seed 0. The image order is an explicit seeded index array, so the DataLoader worker count cannot change it.
- Every timm checkpoint is pinned in its config. TENT uses the paper's ImageNet setting: SGD with momentum 0.9, lr 2.5e-4 at batch 64 (scaled linearly with batch size), one step per batch, and a reset before each corruption.
- All results come from a single seed, so treat differences under about 0.5 points as noise.

## References

- D. Wang, E. Shelhamer, S. Liu, B. Olshausen, T. Darrell. **Tent: Fully Test-Time Adaptation by Entropy Minimization.** ICLR 2021. [arXiv:2006.10726](https://arxiv.org/abs/2006.10726). Our notes are in [`docs/tent-paper-notes.md`](docs/tent-paper-notes.md).
- D. Hendrycks, T. Dietterich. **Benchmarking Neural Network Robustness to Common Corruptions and Perturbations** (ImageNet-C). ICLR 2019.
- Models: ResNet-50 (He et al., 2016), ConvNeXt (Liu et al., 2022), LeViT (Graham et al., 2021) and ViT (Dosovitskiy et al., 2021), all loaded through [timm](https://github.com/huggingface/pytorch-image-models).

## License

Apache-2.0. The original TENT code is MIT licensed, and each project's `NOTICE` keeps its attribution.
