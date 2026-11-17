# Vanilla ViT-B/16 on ImageNet-C weather

The classifier is timm’s `vit_base_patch16_224.orig_in21k_ft_in1k` with the original ViT-B/16 architecture, ImageNet-21k pretraining and ImageNet-1k fine-tuning. It has 86,567,656 parameters (330.2 MiB in FP32). TENT updates 38,400 scale and shift parameters across 25 LayerNorm layers, about 0.044% of the model. LayerNorm uses per-token statistics, so the no-adaptation run also represents the Norm baseline. [Checkpoint model card](https://huggingface.co/timm/vit_base_patch16_224.orig_in21k_ft_in1k)

## Protocol

- Snow, frost, fog and brightness at severity 5. Seed 0, with 2,048 images per corruption for the pipeline check (E1) and 10,000 for the main comparison (E2). Both methods receive the same seeded order. TENT resets the model and optimizer at the start of each corruption.
- One online SGD step per batch, momentum 0.9 and learning rate `0.00025` at batch 64. The batch-size sweep scales the learning rate by `batch_size / 64`. The learning-rate sweep includes `0.001`, the previous ViT-B config value. [TENT paper, section 4](https://arxiv.org/pdf/2006.10726)
- Apple M5, 16 GB unified memory, PyTorch 2.15.0, MPS with BF16 autocast. Compare E4 latency and throughput within the Mac runs. LeViT and ResNet-50 timings were measured on an RTX 3060 Ti. Peak and activation memory in the repo’s profiler are CUDA measurements.
- The local dataset uses the four severity-5 splits from the ImageNet-C mirror at revision `bb0fa9db6d8f94ef279a1f6bbb8024736d542fd7`. The mirror states it preserves the original JPEG bytes and class labels. It drops the original filenames, so the local extraction uses row-number filenames and the same mirror order for every ViT-B run. Exact image identity and order across the ViT-B and teammates’ runs remain unverified. [ImageNet-C mirror provenance](https://huggingface.co/datasets/WNJXYK/TTA-ImageNet-C/tree/bb0fa9db6d8f94ef279a1f6bbb8024736d542fd7)

## E1 pipeline check

| Corruption | No adaptation accuracy | TENT accuracy | Gain (pp) | No adaptation entropy (nats) | TENT entropy (nats) |
|---|---:|---:|---:|---:|---:|
| Snow | 38.57% | 39.94% | +1.37 | 2.475 | 2.307 |
| Frost | 41.85% | 43.41% | +1.56 | 2.213 | 2.111 |
| Fog | 36.52% | 39.99% | +3.47 | 2.658 | 2.408 |
| Brightness | 66.31% | 67.68% | +1.37 | 1.157 | 1.115 |
| Mean | 45.81% | 47.75% | +1.94 | 2.126 | 1.985 |

All four runs matched the baseline’s image manifests and labels. The first batch’s top-1 predictions agreed on each corruption, consistent with scoring before the first update and resetting at each split. Per-image entropy was finite throughout the check slice.

Fog had the largest gain on the 2,048-image slice. Its most common prediction fell from 6.6% to 5.8% of images. E2 measures whether the early accuracy gain persists over the 10,000-image stream.

## E2 main comparison

| Corruption | No adaptation accuracy | TENT accuracy | Gain (pp) | No adaptation entropy (nats) | TENT entropy (nats) |
|---|---:|---:|---:|---:|---:|
| Snow | 39.08% | 46.28% | +7.20 | 2.437 | 1.769 |
| Frost | 42.57% | 48.55% | +5.98 | 2.178 | 1.719 |
| Fog | 37.63% | 50.43% | +12.80 | 2.586 | 1.676 |
| Brightness | 68.44% | 71.56% | +3.12 | 1.109 | 0.928 |
| Mean | 46.93% | 54.21% | +7.28 | 2.077 | 1.523 |

TENT improved accuracy and lowered entropy on each corruption. On fog, it corrected 1,481 baseline errors and introduced 201 errors among the 10,000 images. The share assigned to the most common class fell from 6.5% to 2.4%. On snow, that share rose from 2.8% to 5.6% despite the accuracy gain. It reached 10.9% in the last full 256-image window.

## E3 batch-size sweep

| Batch size | Mean TENT accuracy | Snow accuracy | Snow predictions in most common class |
|---:|---:|---:|---:|
| 1 | 54.17% | 45.30% | 10.3% |
| 2 | 53.91% | 44.05% | 12.9% |
| 4 | 54.13% | 44.88% | 11.0% |
| 16 | 54.22% | 45.54% | 9.4% |
| 64 | 54.21% | 46.28% | 5.6% |

With linear learning-rate scaling, mean accuracy varied by about 0.30 points across the sweep. Snow showed a larger change in prediction concentration at small batch sizes, which the mean accuracy masks.

## E4 cost on Apple M5

| Batch size | Plain inference (ms/batch) | TENT forward (ms/batch) | TENT full step (ms/batch) | TENT p95 (ms/batch) | Images/s, plain → TENT |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.27 | 14.94 | 30.20 | 31.42 | 89 → 33 |
| 64 | 277.16 | 508.79 | 1,235.51 | 1,265.06 | 231 → 52 |

On snow, the full TENT step took 2.7× the plain inference time at batch 1 and 4.5× at batch 64. At batch 64, backpropagation accounted for about 59% of the measured adaptation time. SGD momentum buffers used 0.146 MiB. The batch-64 figures come from 10 timed batches after 5 warmup batches.

## E8 learning-rate sweep

| Learning rate at batch 64 | Snow | Frost | Fog | Brightness | Mean accuracy |
|---:|---:|---:|---:|---:|---:|
| 0.00001 | 39.71% | 43.00% | 39.00% | 68.62% | 47.58% |
| 0.000025 | 40.57% | 43.64% | 40.56% | 68.92% | 48.42% |
| 0.0001 | 43.81% | 45.59% | 45.94% | 70.18% | 51.38% |
| 0.00025 | 46.28% | 48.55% | 50.43% | 71.56% | 54.21% |
| 0.001 | 22.88% | 33.99% | 55.89% | 73.28% | 46.51% |

`0.00025` gave the highest mean accuracy among the five settings on this stream. At `0.001`, snow accuracy fell to 22.88% and frost to 33.99%, even as entropy fell to 0.754 and 1.020 nats respectively. The most common class captured 56.5% of snow predictions and 34.0% of frost predictions. Fog and brightness reached their highest measured accuracy at `0.001`.

## E9 gradient and update sizes

| Corruption | Mean gradient L2 norm | Max gradient L2 norm | Mean update L2 norm |
|---|---:|---:|---:|
| Snow | 6.23 | 9.03 | 0.00527 |
| Frost | 6.01 | 15.5 | 0.00478 |
| Fog | 6.09 | 14.4 | 0.00538 |
| Brightness | 3.05 | 6.91 | 0.00267 |

At `0.00025`, snow, frost and fog had similar mean gradient norms. Brightness had roughly half their mean gradient and update sizes. The gradient-logging run reproduced the main comparison's accuracy on all four corruptions.

## E11 final LayerNorm ablation

| Batch size | Mean accuracy, all norms → final norm frozen | Mean entropy, all norms → final norm frozen (nats) |
|---:|---:|---:|
| 1 | 54.17% → 54.27% | 1.471 → 1.474 |
| 4 | 54.13% → 54.10% | 1.471 → 1.478 |
| 16 | 54.22% → 54.41% | 1.485 → 1.493 |

Freezing the final LayerNorm scale and shift raised mean entropy slightly and changed mean accuracy by at most 0.20 percentage points. The clearest difference was snow at batch 16, where freezing raised accuracy from 45.54% to 46.41% and reduced the most common class's share from 9.4% to 7.1%. These comparisons used the default learning rate with batch-size scaling. They leave open the role of the final layer in the failures at `0.001`.

The 22 planned core runs completed on November 14 at 3:39 a.m. Toronto time. The [full tables](../../tnt-pytorch/outputs/summary.md), [figures](../../tnt-pytorch/outputs/figures) and [run log](../../tnt-pytorch/outputs/vitb_mps.log) are available in the local checkout. Git excludes the dataset and generated outputs.

## Baseline entropy and cross-entropy across severities

A follow-up run evaluated ViT-B/16 without TENT on snow, frost, fog, and brightness at severities 1–5. It used the same checkpoint, dataset mirror revision, seed 0, and 10,000 images per split. The severity-5 rerun matched the original baseline's image manifests and accuracy.

For these 20 splits, mean prediction entropy and mean label-based cross-entropy ranked the splits in the same order (Spearman ρ = 1.00). Each point in the plot represents one corruption at one severity. [Scatter plot](vitb_entropy_loss/raw_entropy_loss_sets.png) · [Split metrics CSV](vitb_entropy_loss/metrics.csv)
