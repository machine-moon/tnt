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
- **Purpose:**
