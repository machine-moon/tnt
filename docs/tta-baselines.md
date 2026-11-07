# Test-time adaptation baselines for ImageNet-C weather

All numbers are percent classification error (lower is better) unless noted. Published
numbers were checked against the papers or their arXiv HTML/PDF versions; they are kept
separate from this repository's measurements because the protocols differ.

## TENT paper anchors (Wang et al., ICLR 2021)

The paper's headline ImageNet-C number averages the 15 corruption types over severity
levels 1--5. The severity-5-only numbers from later papers are substantially higher and
must not be compared with the headline number.

| Method | ImageNet-C error (%) | Notes |
| --- | ---: | --- |
| Source | 59.5 | No adaptation |
| Test-time normalization (BN) | 49.9 | Target batch statistics |
| TENT online | 44.0 | One gradient step per batch |
| TENT offline | 42.3 | Multiple passes |
| ANT | 50.2 | Adversarial noise training |
| AugMix | 51.7 | Robust training |
| ANT + SIN | 47.4 | Robust training + stylized images |

Source: TENT paper, Section 4.1 and the contribution summary. The official repository
reports the same protocol for CIFAR-10-C at severity 5, not for ImageNet-C.

## Severity-5 anchors from later work

These are all-15-corruption means at severity 5, so they are not comparable with the
44.0 headline above.

| Method | Error (%) | Source |
| --- | ---: | --- |
| Source (ResNet-50) | 82.4 | CoTTA, CVPR 2022, Table 6 |
| BN adaptation | 72.1 | CoTTA, Table 6 |
| Test augmentation | 71.4 | CoTTA, Table 6 |
| TENT | 66.5 | CoTTA, Table 6 |
| CoTTA | 63.0 ± 1.8 | CoTTA, Table 6 |
| Source (R-50 BN) | 90.2 | EATA, ICML 2022, Table 2 |
| BN adaptation | 80.0 | EATA, Table 2 |
| TENT | 72.7 | EATA, Table 2 |
| ETA | 67.1 | EATA, Table 2 |
| EATA | 66.6 | EATA, Table 2 |

CoTTA and EATA use different source checkpoints and evaluation harnesses, which explains
part of the gap between 82.4 and 90.2 for the source model. Both nevertheless place TENT
near 66--73% error at severity 5.

## Weather-only reference (published)

EATA's supplementary tables report per-corruption results for ResNet-50 with BatchNorm,
which lets us recompute the exact four-corruption weather mean used in this repository.
The values below average snow, frost, fog, and brightness; the overall row averages the
five severity levels. They come from EATA (Niu et al., ICML 2022), Tables 2 and 12, and
are the closest published apples-to-apples reference for this study.

| Method | Severity 1 | 2 | 3 | 4 | 5 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source | 37.1 | 48.9 | 54.1 | 60.1 | 69.1 | 53.9 |
| BN adaptation | 32.5 | 40.4 | 44.1 | 48.3 | 54.0 | 43.8 |
| TENT | 31.0 | 36.7 | 39.5 | 42.8 | 46.7 | 39.3 |
| ETA | 30.6 | 35.3 | 37.7 | 40.4 | 43.6 | 37.5 |
| EATA | 30.4 | 35.2 | 37.7 | 40.3 | 43.8 | 37.5 |

Protocol: full 50,000 validation images per corruption/severity, ResNet-50 with
BatchNorm, online adaptation, batch size 64. Our main tier uses a fixed stratified
5,000-image subset and therefore has wider confidence intervals; the source-model mean
is the main sanity check for the data pipeline.

## Other methods worth citing

- **SAR** (Niu et al., ICLR 2023) stabilizes entropy minimization with sharpness-aware
  optimization and reliable-sample selection; it is designed for wild, non-stationary
  streams and reports gains over TENT/EATA on ResNet-50 GN and ViT-LN.
- **DeYO** (Lee et al., ICML 2024) adds a pseudo-label probability difference score to
  entropy and reports gains under label shift and batch-size-1 streams.
- **CoTTA** (Wang et al., CVPR 2022) addresses continual adaptation with weight-averaged
  pseudo-labels and stochastic restoration.

These methods change the optimization objective, not just the normalization layer. They
are cited as context; this repository implements the original TENT objective so that the
normalization-layer effect can be isolated.

## Comparability rules used in the report

1. Compare our mean over severities 1--5 with TENT's 44.0 and with the weather-only
   reference in the table above.
2. Compare severity-5 slices only with severity-5 tables (CoTTA/EATA), never with 44.0.
3. Do not compare ConvNeXt-Large with ResNet-50 numbers as if they were the same model;
   the LayerNorm adaptation is a deliberate architectural extension.
4. Published methods use the full 50,000-image validation set per corruption. Our
   1,000-image subset is reported as a reduced large-model tier with seed variability.

## This study (for reference)

Weather-only, fixed 1,000-image subset per cell, mean over severities 1--5 and seeds
46/2004/1867. Accuracy is the primary metric; error is 100 minus accuracy.

| Model | Method | Accuracy (%) | Sev-5 accuracy (%) | Error (%) |
| --- | --- | ---: | ---: | ---: |
| ResNet-50 | Source | 44.7 | 29.8 | 55.3 |
| ResNet-50 | BN adaptation | 51.3 | 41.3 | 48.7 |
| ResNet-50 | TENT | 52.6 | 43.1 | 47.4 |
| ConvNeXt-Large | Source | 73.7 | 66.5 | 26.3 |
| ConvNeXt-Large | TENT | 74.9 | 69.5 | 25.1 |
| ResNet-RS-420 | Source | 58.5 | 46.4 | 41.5 |
| ResNet-RS-420 | BN adaptation | 56.6 | 49.0 | 43.4 |
| ResNet-RS-420 | TENT | 59.1 | 52.4 | 40.9 |

ResNet-50 source is within 1.4 points of the published weather-only source (53.9).
BN adaptation is 4.9 points above the published 43.8, consistent with the smaller batch
size (16 instead of 64), which makes target statistics noisier. TENT is above the
published 39.3 because the 1,000-image cell provides about 62 updates instead of about
3,125; the 5,000-image two-epoch control reaches 41.2% error, supporting the update-budget
interpretation.

The large models are not directly comparable to the published ResNet-50 anchors. Their
value is the scale test: TENT improves both, changes only 0.03--0.21% of parameters, and
costs about 2.6--2.8x the source inference time. An earlier ConvNeXt-Tiny run at 5,000
images per cell collapsed on high-severity frost; ConvNeXt-Large at 1,000 images does not.
Backbone scale and optimization settings therefore matter for LayerNorm adaptation.
