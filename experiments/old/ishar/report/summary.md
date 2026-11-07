# ViT-B/16 weather experiment

Completed 120 runs on Apple M5, each covering 50,000 images at batch 64. Both methods used the same shuffled stream for each seed, corruption and severity. Accuracy, entropy and cross-entropy weight each image equally. Bars average over the three seeds and show one sample standard deviation.

## Entropy and loss

Spearman correlation across the 20 baseline corruption and severity means was 0.998.

## Accuracy

Each row averages over the five severities and three seeds.

| Corruption | Without TENT | With TENT | Change (pp) |
| --- | ---: | ---: | ---: |
| Fog | 56.71% | 68.08% | +11.37 |
| Brightness | 75.18% | 78.04% | +2.86 |
| Snow | 53.18% | 47.55% | -5.64 |
| Frost | 55.35% | 62.37% | +7.02 |

## Over the stream

[Chunked accuracy](chunked_accuracy.png) and [live entropy](live_entropy.png) show batch means across the three seeds. The darker lines average over the last 16 batches, weighted by batch size.

## Adapted parameters

| Model | Adapted parameters | Total parameters | Adapted share |
| --- | ---: | ---: | ---: |
| ViT-B/16 | 38,400 | 86,567,656 | 0.0444% |

## Latency

Latency is the time between consecutive batch completions, including data loading, metric logging and any update. The first batch of each run has no preceding timestamp.

| Method | Mean ms per batch | Timed batches |
| --- | ---: | ---: |
| Without TENT | 279.50 | 46,860 |
| With TENT | 1234.87 | 46,860 |
