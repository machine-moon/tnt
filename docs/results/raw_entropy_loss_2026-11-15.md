# Raw entropy and loss without TENT (2026-11-15, ViT-B added 2026-11-16, Ashwin)

No adaptation (`adapt.method=source`) on ResNet-50, LeViT-256 and ViT-B/16 (`vitb_raw_source`, run on the VM with the teammate's config, BF16), snow, frost, fog and brightness at severities 1–5, 10,000 images per split (the same seeded images as E2, seed 0), batch 64. Each run saves every image's entropy and cross-entropy loss with the true label (`predictions/<corruption>_s<severity>.npz`, field `loss`). The loss uses labels and is for analysis only; TENT never sees it.

Runs (on the VM):

```
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml --name levit_raw_source --set adapt.method=source --set 'data.severities=[1,2,3,4,5]'
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/resnet50_weather.yaml --name resnet50_raw_source --set adapt.method=source --set 'data.severities=[1,2,3,4,5]'
uv run --no-sync --with matplotlib python analysis/plots.py --models resnet50,levit
```

## Check against E2

Severity 5 reproduces E2's no-adaptation runs exactly, so saving the loss changed nothing else.

| Model | Snow | Frost | Fog | Brightness | Mean | E2 no adaptation |
|---|---|---|---|---|---|---|
| LeViT-256 | 40.5% | 40.2% | 48.3% | 71.5% | 50.1% | 50.1% |
| ResNet-50 | 16.9% | 23.6% | 24.6% | 59.3% | 31.1% | 31.1% |
| ViT-B/16 | 39.06% | 42.58% | 37.62% | 68.46% | 46.93% | 46.93% (teammate's E2 on a Mac: 39.08 / 42.57 / 37.63 / 68.44) |

**Same images as the teammate's ViT-B runs.** ViT-B on the VM's ImageNet-C copy matches the teammate's E2 (Hugging Face mirror, Apple M5) within 0.02 points per corruption, one or two images out of 10,000 (BF16 on different hardware). A different set of 10,000 images would differ by about a point. So both copies give the same images in the same seeded order, and the "image identity unverified" caveat in `vitb_weather_mps.md` no longer applies.

## Figure 2: mean entropy vs mean loss (`figures/raw_entropy_loss_sets_2026-11-16.png`, three models; the 2026-11-15 version has two)

One point per corruption and severity (20 per model), as in Figure 2 of the TENT paper. Spearman rank correlation over the 20 points: **ResNet-50 1.00, LeViT 0.99, ViT-B 1.00.**

## LeViT-256 per split (from `figures/raw_entropy_loss_levit_2026-11-15.png`; all 10,000 images)

Mean entropy (nats) / mean loss / accuracy.

| Severity | Snow | Frost | Fog | Brightness |
|---|---|---|---|---|
| 1 | 1.21 / 1.39 / 67.8% | 1.08 / 1.24 / 71.0% | 1.01 / 1.15 / 72.5% | 0.74 / 0.87 / 78.5% |
| 2 | 1.84 / 2.35 / 51.9% | 1.56 / 1.93 / 59.0% | 1.13 / 1.28 / 69.8% | 0.78 / 0.91 / 77.8% |
| 3 | 1.77 / 2.14 / 54.6% | 1.94 / 2.60 / 49.2% | 1.35 / 1.52 / 65.4% | 0.84 / 0.96 / 76.7% |
| 4 | 2.15 / 2.73 / 45.7% | 2.02 / 2.76 / 47.1% | 1.55 / 1.78 / 60.9% | 0.93 / 1.05 / 74.4% |
| 5 | 2.30 / 3.12 / 40.5% | 2.27 / 3.29 / 40.2% | 2.12 / 2.58 / 48.3% | 1.08 / 1.20 / 71.5% |

## ViT-B/16 per split (from `figures/raw_entropy_loss_vitb_2026-11-16.png`; all 10,000 images)

Mean entropy (nats) / mean loss / accuracy.

| Severity | Snow | Frost | Fog | Brightness |
|---|---|---|---|---|
| 1 | 1.06 / 1.25 / 70.8% | 0.94 / 1.16 / 72.3% | 1.06 / 1.26 / 69.8% | 0.67 / 0.80 / 79.7% |
| 2 | 1.72 / 2.12 / 55.2% | 1.40 / 1.80 / 61.4% | 1.26 / 1.52 / 65.4% | 0.71 / 0.84 / 78.4% |
| 3 | 1.64 / 2.06 / 56.3% | 1.81 / 2.45 / 51.7% | 1.56 / 1.94 / 58.3% | 0.78 / 0.94 / 76.3% |
| 4 | 2.13 / 2.79 / 45.6% | 1.87 / 2.57 / 49.8% | 1.80 / 2.26 / 53.3% | 0.90 / 1.09 / 73.4% |
| 5 | 2.44 / 3.25 / 39.1% | 2.18 / 3.06 / 42.6% | 2.59 / 3.40 / 37.6% | 1.11 / 1.35 / 68.5% |

ResNet-50's per-split table: not yet copied here (in `outputs/resnet50_raw_source/metrics.csv` and `raw_entropy_loss_resnet50.png` on the VM).

## Measured

- Before adaptation, mean entropy rises with mean loss almost perfectly across corruptions and severities on both models (ρ = 1.00 and 0.99).
- LeViT's fog splits lie on the same trend as the other corruptions. Without adaptation fog is not LeViT's hardest corruption: 48.3% at severity 5, above snow (40.5%) and frost (40.2%). ResNet-50 is weaker on every corruption.
- Brightness is the mildest corruption for both models; snow and frost are the hardest at severity 5.
- ViT-B: fog at severity 5 is its **hardest** split (highest entropy 2.59 and loss 3.40, accuracy 37.6%), yet TENT helps ViT-B most on fog (+12.8 points, teammate's E2). On LeViT fog is a middling split and TENT breaks it. How hard a corruption is before adaptation does not predict whether TENT fails.
- LeViT's snow severity 3 is slightly easier than severity 2 (54.6% vs 51.9%), and so is ViT-B's (56.3% vs 55.2%): a property of ImageNet-C's snow levels, not of our code.
- Per image (LeViT figure): correct predictions sit at low loss that grows slowly with entropy; wrong predictions spread over high loss at almost every entropy, including low entropy (confidently wrong, most visible on brightness). Fog's panels look like snow's and frost's.

## Interpretation

- TENT's premise (lower entropy goes with lower loss) holds for both models at the dataset level, including LeViT on fog. LeViT starts fog from a reasonable accuracy (48.3% without adaptation, 54.8% with Norm), and TENT drives it to 26.7%. So the fog failure is not explained by entropy being a poor signal, or by fog being especially hard, before adaptation; it arises during the updates, consistent with E8 (step size) and E9 (gradient size).
- Not comparable in size with the paper's ρ = 0.61 (15 corruptions on CIFAR-100-C): we have 4 corruptions, and within each one the severities rise together, which pushes ρ up. Say "consistent with the paper", not "stronger".
- A dataset-level correlation says entropy is a sensible objective on average; it does not say following its gradient is stable, which is what fails on LeViT fog.

## Report use

Figure 2 = the mean-entropy figure. The per-image figure stays in the repo (it shows that confidently wrong predictions exist).
