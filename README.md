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

Unless stated otherwise, every experiment uses the four ImageNet-C weather corruptions (snow, frost, fog and brightness) at severity 5, random seed 0, a batch size of 64, and the first 10,000 images of each corruption in a fixed, seeded random order. Every model and method sees the same images in the same order. TENT always runs exactly as published: stochastic gradient descent with momentum 0.9, a learning rate of 0.00025 at batch size 64, one update per batch, and a reset to the pretrained weights before each corruption. Experiment IDs follow `scripts/plan.py`.

Terms used below:

- **Accuracy:** the percentage of images whose predicted class is correct (top-1 accuracy).
- **Mean accuracy:** the average of the four corruptions' accuracies for one model and one method, with each corruption weighted equally.
- **Entropy:** how uncertain a prediction is, from 0 (fully confident) to ln 1000 ≈ 6.91 (equally likely across all 1,000 classes). TENT lowers this.
- **Collapse rate:** the share of predictions that go to the single most common predicted class. About 1% or less is healthy, and 100% means every image gets the same class.

#### E1: Correctness check

- **Runs:** no adaptation, Norm and TENT on a 2,048-image slice of each corruption.
- **Purpose:** confirm that the pipeline works before running the full experiments. Norm and TENT should give higher accuracy than no adaptation on snow, frost and fog.
- **Output:** the accuracy of each method on each corruption, and a pass or "check" result per corruption.
- **Status:** done for ResNet-50, LeViT and ViT-B. LeViT's fog accuracy with TENT already falls below Norm's on this slice, which shows the fog failure is a real result and not a pipeline bug.

#### E2: Main comparison

- **Runs:** no adaptation, Norm and TENT on all four corruptions. ResNet-50 and LeViT are also rerun on the full 50,000-image stream of each corruption, the length used in the TENT paper.
- **Purpose:** measure how much TENT changes each model's accuracy, and separate two effects. The gain of Norm over no adaptation shows the effect of using test-batch statistics. The gain of TENT over Norm shows the effect of TENT's entropy update. The 50,000-image runs check that we reproduce the paper's results on ResNet-50, and test whether a longer stream changes the outcome.
- **Output:** the main results table. For each model and method: the accuracy on each corruption, the mean accuracy over the four corruptions, the gain in mean accuracy over no adaptation and over Norm, the mean entropy, and the collapse rate.
- **Status:** done for ResNet-50, LeViT and ViT-B (the 50,000-image runs for ResNet-50 and LeViT only).

#### E3: Batch-size sweep

- **Runs:** Norm and TENT at batch sizes 1, 2, 4, 16 and 64. The learning rate is scaled in proportion to the batch size (0.00025 × batch size ÷ 64), so that the amount of adaptation per image stays comparable. No adaptation doesn't depend on batch size, so E2's run is reused.
- **Purpose:** find the batch size at which Norm and TENT start to fail, and determine whether the failure comes from the batch statistics (in which case Norm fails too) or from TENT's update (in which case only TENT fails).
- **Output:** mean accuracy against batch size for each method, together with the collapse rate.
- **Status:** done for all three models. LeViT at batch size 1 uses the head fix (see below).

#### E4: Cost profile

- **Runs:** no adaptation, Norm and TENT, profiled at batch sizes 1 and 64. Each profile discards 10 warm-up batches and averages 50 timed batches.
- **Purpose:** measure the extra computation and memory that Norm and TENT need compared with plain inference.
- **Output:** the average time per batch, split for TENT into the forward pass, loss computation, backward pass and optimizer step. Also the throughput (images per second) and the activation memory (the memory used by intermediate results during a batch). Peak memory is not reported, because it includes input batches that the profiler preloads.
- **Status:** done for all three models. ViT-B was profiled on an Apple M5, so its times can't be compared with the RTX GPU times of the other two models.

#### E6: Behaviour over the stream (no new runs)

- **Uses:** the per-image predictions saved by E2, in the order the images were processed.
- **Purpose:** show *when* during the stream a failure starts, and whether TENT's accuracy improves or degrades as it adapts. A single overall accuracy hides this.
- **Output:** two curves per model, method and corruption, plotted against the number of images seen:
  - **chunked accuracy:** the accuracy within each consecutive window of 500 images;
  - **live entropy:** the mean entropy within each window.

  Also example images that TENT corrected (wrong before adaptation, right after) or broke (right before, wrong after), made with `analysis/qualitative.py`.
- **Status:** the curves are done for all three models. The example images are still to be made.

#### E7: BatchNorm statistics by layer (BatchNorm models only)

- **Runs:** forward passes only, with no adaptation, on the 2,048-image slice of each corruption.
- **Purpose:** measure how far each corruption moves each layer's feature statistics (mean and variance) away from the statistics the layer learned during training. It tests whether LeViT's failure on fog happens simply because fog is the largest shift.
- **Output:** the size of the statistics shift for each layer and each corruption.
- **Status:** done for ResNet-50 and LeViT. It doesn't apply to ViT-B, which has no BatchNorm.

#### E8: Learning-rate sensitivity

- **Runs:** TENT at batch size 64 with learning rates from 0.00001 to 0.001, extended down to 0.0000001 for LeViT.
- **Purpose:** test whether the published learning rate of 0.00025 is the cause of a failure, and whether any learning rate makes TENT more accurate than Norm.
- **Output:** accuracy on each corruption and mean accuracy against the learning rate, with Norm's accuracy shown for reference.
- **Status:** done for all three models.

#### E9: Update size

- **Runs:** TENT at batch size 64, recording for every update the gradient norm (the overall size of the gradient over all adapted parameters) and the size of the resulting parameter change.
- **Purpose:** check whether TENT's updates on fog are unusually large, which would explain a failure caused by steps that are too big.
- **Output:** the gradient norm and update size for every update over the stream, for each corruption, including the size of the first update.
- **Status:** done for all three models.

#### E13: Seed check

- **Runs:** E2 repeated with seeds 1 and 2. The seed decides which 10,000 images are drawn from the 50,000 and how they are grouped into batches.
- **Purpose:** estimate how much the results vary from one run to another, since all other experiments use a single seed.
- **Output:** the mean accuracy over the three seeds and its standard deviation, for each model and method.
- **Status:** done for ResNet-50 and LeViT. The report uses seed 0 and mentions this variation in the limitations.

#### Raw: Entropy vs loss without TENT

- **Runs:** no adaptation on all four corruptions at every severity from 1 to 5, saving each image's entropy and its cross-entropy loss with respect to the true label (run names `<model>_raw_source`). The loss uses the labels and is for analysis only; TENT never sees it.
- **Purpose:** check TENT's core assumption before any adaptation takes place: does a model's uncertainty (entropy, which needs no labels) rise and fall with its error (loss, which needs labels)? This is the equivalent of Figure 2 in the TENT paper.
- **Output:** for each model, one point per corruption and severity at that set's mean entropy and mean loss (20 points per model), with Spearman's rank correlation between the two. Also a per-image version showing every image's entropy and loss.
- **Status:** done for ResNet-50, LeViT and ViT-B.

#### Head fix (LeViT at batch size 1 only)

LeViT has two BatchNorm layers after global pooling, which see a single value per image. At batch size 1, batch statistics can't be computed for them, and PyTorch raises an error. In those runs only, the two layers keep their training statistics and are not adapted. Every other run is TENT exactly as published.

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

† ViT-B/16 was run on an Apple M5 (MPS, bfloat16), while the other models ran on an RTX 3060 Ti, so its timings are not comparable. Its images are the same as ours: rerunning the unadapted model on our GPU matches its accuracy within 0.02 points per corruption.

The ViT-B/16 rerun covers 50,000 images per split across four corruptions, five severities, and three seeds. [Rerun report](ishar-experiments/report/summary.md)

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

The steps below reproduce every result in this README, from installation to the final tables and figures. All commands are run from the `tnt-pytorch/` folder unless stated otherwise.

### 1. Requirements

- **Python 3.12 or 3.13** and [uv](https://docs.astral.sh/uv/), which installs the exact package versions pinned in `uv.lock`.
- **An NVIDIA GPU** with CUDA 12.6 or 13. Our ResNet-50 and LeViT results were produced on an RTX 3060 Ti with 8 GB of memory, which is enough for all of their experiments. A CPU works for the tests and quick checks but is far too slow for the full experiments. For Apple Silicon (MPS), see [`tnt-pytorch/README.md`](tnt-pytorch/README.md).
- **At least 30 GB of free disk space** for the dataset (12.8 GB download, kept after extraction) and the results.

### 2. Install

```bash
git clone https://github.com/machine-moon/tnt.git
cd tnt/tnt-pytorch

# GPU with CUDA 13 (use --group cu126 instead for CUDA 12.6)
uv sync --no-default-groups --group cu130 --group dev
```

After this step, run every command with `uv run --no-sync`. Without `--no-sync`, uv reinstalls the default CPU-only version of PyTorch.

### 3. Download the data

```bash
uv run --no-sync tnt-pytorch download --root data
```

This downloads the official ImageNet-C weather archive (12.8 GB), checks its checksum and extracts it into `data/ImageNet-C/`. It contains all four weather corruptions at all five severities, which the raw entropy/loss runs need. Check that the severities are present:

```bash
ls data/ImageNet-C/fog      # should list 1 2 3 4 5
```

### 4. Check the installation

```bash
uv run --no-sync --with matplotlib pytest -q
uv run --no-sync tnt-pytorch eval --config cfgs/imagenet_c_weather.yaml --num-examples 512
```

The tests should all pass. The second command runs TENT on 512 images per corruption with the default ResNet-50 config, as a quick end-to-end check.

### 5. Run the experiments

`scripts/plan.py` prints the exact command for every run of an experiment, for one model at a time. Piping its output into `bash` runs them in order. Each run writes to its own folder in `outputs/`, so finished runs are never overwritten; rerunning a command whose folder already exists stops with an error unless you add `--overwrite`.

**Main experiments (E1–E4 and E6–E9),** for each model (`resnet50`, `levit` or `vitb`):

```bash
uv run --no-sync python scripts/plan.py --model levit --only E1,E2,E3,E4,E6,E7,E8,E9          # print the commands first
uv run --no-sync python scripts/plan.py --model levit --only E1,E2,E3,E4,E6,E7,E8,E9 | bash   # run them
```

Experiments that do not apply to a model (for example E7 on ViT-B, which has no BatchNorm) are skipped automatically. Always pass `--only`, because without it `plan.py` also prints experiments that are not part of the reported results.

**Lower learning rates for LeViT (part of E8):**

```bash
uv run --no-sync python scripts/plan.py --model levit --only E8 --lrs 0.0000001,0.000001,0.000003 | bash
```

**Full 50,000-image stream (part of E2), for ResNet-50 and LeViT:**

```bash
uv run --no-sync python scripts/plan.py --model resnet50 --only E2 --prefix resnet50full --set data.num_examples=50000 | bash
uv run --no-sync python scripts/plan.py --model levit --only E2 --prefix levitfull --set data.num_examples=50000 | bash
```

**Seed check (E13),** run for ResNet-50 and LeViT (replace `levit` with `resnet50`):

```bash
uv run --no-sync python scripts/plan.py --model levit --only E13 | bash
```

**Raw entropy vs loss without TENT,** one run per model covering all five severities:

```bash
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml \
    --name levit_raw_source --set adapt.method=source --set 'data.severities=[1,2,3,4,5]'
```

Replace `levit` with `resnet50` or `vitb` (in both the config name and the run name) for the other models.

**Long runs.** The main experiments for one model can take hours. To keep them running after you disconnect from a remote machine, start them in the background and follow the log:

```bash
nohup bash -c "uv run --no-sync python scripts/plan.py --model levit --only E1,E2,E3,E4,E6,E7,E8,E9 | bash" > levit_main.log 2>&1 &
tail -f levit_main.log      # Ctrl+C stops watching, not the run
```

### 6. Build the tables and figures

```bash
uv run --no-sync python analysis/summarize.py --models resnet50,levit,vitb
uv run --no-sync --with matplotlib python analysis/plots.py --models resnet50,levit,vitb
uv run --no-sync python analysis/qualitative.py --corruption fog --severity 5 \
    --source-dir outputs/levit_e2_norm --adapted-dir outputs/levit_e2_tent \
    --out outputs/figures/qual_levit_fog.png
```

- `summarize.py` writes every table to `outputs/summary.md`.
- `plots.py` writes every figure to `outputs/figures/`, including the stream plots (`e6_stream.png`) and the entropy/loss figures (`raw_entropy_loss_sets.png` and one per-image figure per model).
- `qualitative.py` writes a sheet of example images that TENT fixed or broke, here for LeViT on fog compared with Norm.

These scripts only read saved results, so they can be rerun at any time without rerunning a model.

### 7. Where the results are

Each run writes to `outputs/<run name>/`:

- `config.yaml`: the exact settings used;
- `metrics.csv`: one row per corruption and severity, with accuracy, entropy, collapse rate and timing;
- `results.json`: a summary of the run, including the model's parameter counts;
- `predictions/<corruption>_s<severity>.npz`: every image's prediction, true label, entropy, confidence and loss, in the order processed.

The `outputs/` folder is not committed to git. Copies of the main result tables are kept in [`docs/results/`](docs/results/), and the findings are recorded in [`docs/findings.md`](docs/findings.md).

## Reproducibility

- Seed 0. The image order is an explicit seeded index array, so the DataLoader worker count cannot change it.
- Every timm checkpoint is pinned in its config. TENT uses the paper's ImageNet setting: SGD with momentum, lr 2.5e-4 at batch 64 (scaled linearly with batch size in E3), one step per batch, and a reset before each corruption. The paper does not state the momentum coefficient, and we use 0.9.
- All reported results come from a single seed. Across three seeds (E13), the standard deviation of mean accuracy is under 0.35 points for no adaptation, Norm and ResNet-50's TENT, but 6.9 points for LeViT's TENT (mean 42.4%, against 54.5% for Norm). The direction of the LeViT result holds, while the size of its drop depends on the seed.

## ResNet-50 and LeViT under the experiment plan (Ashwin)

The plan's grid for ResNet-50 (`resnet50.tv_in1k`) and LeViT-256 (`levit_256.fb_dist_in1k`): without TENT and with
TENT, seeds 46, 67 and 1101, fog/brightness/snow/frost, severities 1-5, all 50,000 images per split, batch 64,
learning rate 0.00025 (120 runs per model). Results are in [`ashwin-experiments/`](ashwin-experiments/), one folder per
run (`<model>/<without-tnt|with-tnt>/seed-*/<corruption>/severity-*/trace.csv`, plus `best.pt` with TENT), and the
figures and tables in [`ashwin-experiments/figures/`](ashwin-experiments/figures/). From `tnt-pytorch/`:

```bash
uv run --no-sync python scripts/ashwin_weather_grid.py --model resnet50      # 120 runs; rerunning resumes
uv run --no-sync python scripts/ashwin_weather_grid.py --model levit
uv run --no-sync --with matplotlib python analysis/figures.py                 # figures and tables
```

`ashwin_weather_grid.py --help` lists the options (`--data`, `--device`, `--seeds`, `--corruptions`, `--severities`,
`--num-examples`, `--dry-run`). Every figure and table in `ashwin-experiments/figures/` was produced by
`analysis/figures.py` (the command above) from the `trace.csv` files: the entropy-vs-loss scatter per model
(`entropy_vs_loss_<model>.png`), accuracy by severity per corruption (`accuracy_<corruption>.png`), chunked accuracy
and live entropy over the stream (`stream_accuracy_<model>.png`, `stream_entropy_<model>.png`), the adapted-parameter
and latency tables (`adapted_params.md`, `latency.md`) and the numbers behind them (`runs.csv`, `accuracy.csv`,
`entropy_loss.csv`). Add other models' result folders with `--model name=path`.

## References

- D. Wang, E. Shelhamer, S. Liu, B. Olshausen, T. Darrell. **Tent: Fully Test-Time Adaptation by Entropy Minimization.** ICLR 2021. [arXiv:2006.10726](https://arxiv.org/abs/2006.10726). Our notes are in [`docs/tent-paper-notes.md`](docs/tent-paper-notes.md).
- D. Hendrycks, T. Dietterich. **Benchmarking Neural Network Robustness to Common Corruptions and Perturbations** (ImageNet-C). ICLR 2019.
- Models: ResNet-50 (He et al., 2016), LeViT (Graham et al., 2021), ViT (Dosovitskiy et al., 2021) and ConvNeXt (Liu et al., 2022), all loaded through [timm](https://github.com/huggingface/pytorch-image-models).

## License

Apache-2.0. The original TENT code is MIT licensed, and each project's `NOTICE` keeps its attribution.
