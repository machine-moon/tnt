# Standard experiment protocol (ResNet-50, LeViT-256, ViT-B/16, ConvNeXt-Large)

This document fixes one protocol for all four models, so that every number in the report is directly comparable. Results produced under a different protocol (for example the independent ConvNeXt-Large and ResNet-RS-420 study, which used 1,000 images, batch size 16 and all five severities) are not mixed into these tables.

## 1. Models

| Model | Timm checkpoint | Normalization | Config |
|---|---|---|---|
| ResNet-50 | `resnet50.tv_in1k` (original torchvision weights, ImageNet-1k) | BatchNorm | `cfgs/resnet50_weather.yaml` |
| LeViT-256 | `levit_256.fb_dist_in1k` (ImageNet-1k, distilled) | BatchNorm, including inside attention and two layers after pooling | `cfgs/levit_weather.yaml` |
| ViT-B/16 | `vit_base_patch16_224.orig_in21k_ft_in1k` (ImageNet-21k, fine-tuned on 1k) | LayerNorm only | `cfgs/vitb_weather.yaml` |
| ConvNeXt-Large | `convnext_large.fb_in22k_ft_in1k` (ImageNet-22k, fine-tuned on 1k, 224 × 224) | LayerNorm only | `cfgs/convnext_weather.yaml` |

ConvNeXt-Large uses the 224 × 224 checkpoint, not the 384 × 384 fine-tune (`fb_in22k_ft_in1k_384`) used in the independent study, so that all four models are evaluated at their native resolution.

## 2. Fixed settings (identical for all four models)

| Setting | Value |
|---|---|
| Corruptions | ImageNet-C snow, frost, fog and brightness |
| Severity | 5 for every experiment except E12 (severities 1–4, for no adaptation, Norm and TENT) and the raw entropy/loss runs (severities 1–5, no adaptation). |
| Images | The first 10,000 of each corruption's 50,000 images, in a fixed random order (seed 0). Every model and method sees the same images in the same order. |
| Preprocessing | ImageNet-C images used at their native 224 × 224, no resizing or cropping, normalized with each model's own pretrained mean and standard deviation |
| Batch size | 64 (varied only in E3) |
| Methods | No adaptation, Norm and TENT. For the LayerNorm models (ViT-B, ConvNeXt-Large), Norm is identical to no adaptation, so only no adaptation and TENT are run. |
| TENT optimizer | SGD, momentum 0.9, no weight decay |
| Learning rate | 0.00025 at batch size 64. In E3, scaled linearly with the batch size (0.00025 × batch size ÷ 64). Varied only in E8. |
| Updates | One update per batch, predictions recorded before the update (online) |
| Reset | Model and optimizer reset to the pretrained state before each corruption |
| Head fix | Only for LeViT at batch size 1, where TENT cannot otherwise run |
| Seed | 0 for every reported result. Seeds 1 and 2 only in E13. |
| Precision | 32-bit for ResNet-50 and LeViT. BF16 mixed precision for ViT-B and ConvNeXt-Large, to fit in memory. |
| Hardware for timing (E4) | One GPU for all four models (the course VM's RTX 3060 Ti), so that costs are comparable. Accuracy results may come from other machines. |

## 3. Experiments

| Experiment | What is run | ResNet-50 | LeViT-256 | ViT-B/16 | ConvNeXt-Large |
|---|---|---|---|---|---|
| **E1** Correctness check | All methods, 2,048 images per corruption | Done | Done | Done | **To run** |
| **E2** Main comparison | All methods, 10,000 images per corruption | Done | Done | Done | **To run** |
| **E2 (50,000 images)** | No adaptation, Norm and TENT on the full stream | Done (paper reproduction) | Done (does a longer stream fix the failure?) | Not required | Not required |
| **E3** Batch-size sweep | Norm and TENT at batch 1, 2, 4, 16, 64 | Done | Done | Done | **To run** |
| **E4** Cost profile | All methods at batch 1 and 64, on the VM GPU | Done | Done | **Rerun on the VM** (the existing run is on a Mac) | **To run** |
| **E6** Stream behaviour | No new runs: chunked accuracy and live entropy from E2, in 500-image windows; example images | Done (images to make) | Done (images to make) | **Redraw at 500-image windows** (needs E2's saved predictions on the VM) | From E2 |
| **E7** BatchNorm statistics | Forward passes, 2,048 images | Done | Done | Not applicable (no BatchNorm) | Not applicable (no BatchNorm) |
| **E8** Learning-rate sweep | TENT at 0.00001, 0.000025, 0.0001, 0.00025 and 0.001 | Done | Done (plus 0.0000001–0.000003 as a diagnostic) | Done | **To run** |
| **E9** Update size | TENT with gradient logging | Done | Done | Done | **To run** |
| **E12** Severity sweep | No adaptation, Norm and TENT at severities 1–4 (severity 5 is E2), with gradient logging on the TENT runs | **To run** | **To run** | **To run** | **To run** |
| **E13** Seed check | E2 with seeds 1 and 2 | Done | Done | **To run** | **To run** |
| **Raw** Entropy vs loss | No adaptation at severities 1–5 | Done | Done | Done | **To run** |

E10, E11, option A and the F1–F3 layer diagnostics are not part of the standard protocol.

## 4. Metrics (identical for all four models)

- **Accuracy** per corruption and **mean accuracy** over the four corruptions (primary).
- **Gain** in mean accuracy over no adaptation and over Norm.
- **Mean entropy**.
- **Chunked accuracy** and **live entropy** in consecutive 500-image windows (E6).
- **Raw entropy vs loss:** mean entropy against mean cross-entropy loss per corruption and severity, with Spearman's rank correlation.
- **Accuracy against severity** (E12 with E2), **against batch size** (E3) and **against learning rate** (E8), and the **gradient norm** of each update (E9, and E12 at severities 1–4).
- **Cost:** time per batch (forward, loss, backward, optimizer step), throughput and activation memory, at batch 1 and 64 (E4).
- **Model size:** total parameters, adapted parameters and adapted share.

Precision, recall, F1, top-5 accuracy and collapse rate are not reported.

## 5. Commands for the remaining runs

Run from `tnt-pytorch/` on the VM, after `git pull`. Each line can be wrapped in `nohup … &` for long runs.

**E12 for every model** (gradient logging on, so the fog gradient is recorded at each severity):

```bash
uv run --no-sync python scripts/plan.py --model levit --only E12 --set experiment.log_gradients=true | bash
```

Repeat with `resnet50`, `vitb` and `convnext`. Gradient logging only affects the TENT runs.

**ConvNeXt-Large (everything else):**

```bash
uv run --no-sync python scripts/plan.py --model convnext --only E1,E2,E3,E4,E6,E8,E9,E13 | bash
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/convnext_weather.yaml \
    --name convnext_raw_source --set adapt.method=source --set 'data.severities=[1,2,3,4,5]'
```

**ViT-B (to complete the standard):**

```bash
uv run --no-sync python scripts/plan.py --model vitb --only E2,E4,E13 | bash
```

E2 is rerun on the VM so that its saved predictions are available there for the E6 stream figure, and E4 so that its costs are measured on the same GPU as the other models.

**Tables and figures for all four models:**

```bash
uv run --no-sync python analysis/summarize.py --models resnet50,levit,vitb,convnext
uv run --no-sync --with matplotlib python analysis/plots.py --models resnet50,levit,vitb,convnext
```

## 6. Priority, given the experiment freeze

The ConvNeXt-Large runs are the most expensive (198M parameters, roughly 10–20 times slower than ResNet-50), and E12 costs about four times E2 for each model. If not everything fits before the freeze, run in this order:

1. ConvNeXt-Large E2 and the raw entropy/loss run (main table and Figure 2).
2. E12 for LeViT, then ResNet-50 and ViT-B (severity figure; LeViT first because its fog failure is the main question).
3. ViT-B E2 and E4 on the VM (stream figure and comparable costs).
4. ConvNeXt-Large E8, E9 and E12.
5. ConvNeXt-Large E3 and E4.
6. E13 for ViT-B and ConvNeXt-Large.

Any experiment not completed is reported as "not run" for that model, rather than replaced with a result from a different protocol.

## 7. Known risks

- **ConvNeXt-Large memory at batch size 64.** TENT needs a backward pass through the whole network, and it is not yet known whether ConvNeXt-Large fits on the 8 GB GPU at batch size 64, even with BF16. Check this with E1 (2,048 images) first. The same applies to ViT-B, whose TENT runs so far were on a Mac with 16 GB of memory. If it runs out of memory, run it on a larger GPU instead of lowering the batch size, because a different batch size would break the standard.
- **ConvNeXt-Large pretraining.** Like ViT-B, it was pretrained on ImageNet-22k, whereas ResNet-50 and LeViT were trained on ImageNet-1k only. This is stated as a difference between the models, not corrected for.
