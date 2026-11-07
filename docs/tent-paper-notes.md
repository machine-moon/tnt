# TENT paper notes

Source: *Tent: Fully Test-Time Adaptation by Entropy Minimization*, Dequan Wang, Evan Shelhamer, Shaoteng Liu, Bruno Olshausen, Trevor Darrell. ICLR 2021 Spotlight. arXiv:2006.10726v3.

## Project scope

These implementations target **ImageNet-C weather** only:

`snow`, `frost`, `fog`, `brightness`.

The method itself is dataset-agnostic; the code deliberately supports one benchmark family.

## Setting

Fully test-time adaptation has only the trained model and unlabeled target data. It has no source data, no target labels, and does not alter training.

## Objective

For prediction probabilities `p(y_c)`, minimize Shannon entropy:

```text
H(y_hat) = -sum_c p(y_hat_c) log p(y_hat_c)
```

The loss is computed over a batch so that shared parameters cannot collapse each individual prediction to a one-hot vector.

## Feature modulation

1. Normalize features with target batch statistics `mu, sigma`.
2. Apply channel-wise affine scale and shift: `x' = gamma * x_bar + beta`.
3. Optimize only `gamma` and `beta`.

Source running statistics are discarded. The adapted parameters are typically less than 1% of the model.

## Algorithm

- Collect affine parameters from normalization layers; freeze everything else.
- For each test batch: forward, compute mean entropy, backpropagate, and update.
- The update follows the prediction for the current batch, so it affects the next batch unless the forward pass is repeated.
- Online adaptation continues over the test stream.
- Offline adaptation repeats passes over the test set.
- Episodic adaptation resets for each batch/instance.

## ImageNet settings from the paper

- SGD with momentum
- Batch size 64
- Learning rate 2.5e-4
- One epoch of test-time optimization
- Reset for each corruption and severity combination

## ImageNet-C results from the paper

- Tent online: 44.0% error (15 corruptions, severity levels 1--5)
- Tent offline: 42.3% error
- Test-time normalization baseline: 49.9% error
- Previous robust-training state of the art: 50.2% error

Severity-5-only numbers are much higher and are reported separately in
`docs/tta-baselines.md`. The weather-only mean recomputed from EATA's supplementary
tables is 53.9% (source), 43.8% (BN), and 39.3% (TENT).

## Implementation mapping

- Strict norm-only adaptation; no last-layer or full-model fallback.
- PyTorch: BatchNorm1d/2d/3d, SyncBatchNorm, LayerNorm, GroupNorm, InstanceNorm1d/2d/3d, RMSNorm.
- BatchNorm uses target batch statistics.
- Other normalization layers expose only affine parameters.
- `Tent` returns the prediction computed before the current batch's update.
- Defaults: `steps=1`, `episodic=False`, SGD momentum, lr 2.5e-4.

## Caveat

The paper reports that Tent is not a universal win: it fails on MNIST to SVHN and does not improve on natural shifts such as ImageNetV2. Entropy minimization needs batches and cannot update on a single point without a proxy.
