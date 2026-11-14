# Results summary

## E1 Correctness check (batch 64, check slice)

| model | method | snow | frost | fog | brightness | beats source on snow/frost/fog |
|---|---|---|---|---|---|---|
| resnet50 | Norm | 16.3% → 34.3% | 23.5% → 33.1% | 23.6% → 48.2% | 58.6% → 64.5% | pass |
| resnet50 | TENT | 16.3% → 34.8% | 23.5% → 33.7% | 23.6% → 49.3% | 58.6% → 64.7% | pass |
| levit | Norm | 39.3% → 42.7% | 40.4% → 45.9% | 48.3% → 53.9% | 70.0% → 71.6% | pass |
| levit | TENT | 39.3% → 42.8% | 40.4% → 45.8% | 48.3% → 37.9% | 70.0% → 71.6% | **CHECK** |

Pass = beats no adaptation on snow, frost and fog. Brightness is expected to barely change.

## E2 Main comparison, batch 64 (Table 1)

| model | method | snow | frost | fog | brightness | mean | gain vs no adapt. | gain vs Norm | collapse | confidence | entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50 | No adaptation | 16.9% | 23.6% | 24.6% | 59.3% | 31.1% |  |  | 7.8% | 46.3% | 2.57 |
| resnet50 | Norm | 34.3% | 32.9% | 48.2% | 65.2% | 45.2% | +14.1 |  | 0.4% | 45.2% | 2.75 |
| resnet50 | TENT | 40.6% | 37.4% | 53.4% | 66.3% | 49.4% | +18.3 | +4.2 | 0.4% | 51.9% | 2.28 |
| resnet50full | No adaptation | 16.6% | 23.1% | 24.0% | 59.1% | 30.7% |  |  | 7.9% | 46.0% | 2.58 |
| resnet50full | Norm | 34.3% | 33.0% | 47.9% | 65.2% | 45.1% | +14.4 |  | 0.4% | 45.0% | 2.76 |
| resnet50full | TENT | 47.2% | 41.1% | 57.4% | 67.4% | 53.3% | +22.6 | +8.2 | 0.3% | 59.2% | 1.78 |
| levit | No adaptation | 40.5% | 40.2% | 48.3% | 71.5% | 50.1% |  |  | 4.4% | 61.3% | 1.94 |
| levit | Norm | 44.0% | 46.7% | 54.8% | 72.4% | 54.5% | +4.4 |  | 0.5% | 52.5% | 2.60 |
| levit | TENT | 44.8% | 46.9% | 26.7% | 72.4% | 47.7% | -2.4 | -6.8 | 0.5% | 48.0% | 2.86 |
| levitfull | No adaptation | 40.9% | 39.6% | 48.3% | 71.3% | 50.0% |  |  | 4.4% | 61.2% | 1.94 |
| levitfull | Norm | 44.4% | 46.5% | 54.3% | 72.4% | 54.4% | +4.3 |  | 0.5% | 52.3% | 2.61 |
| levitfull | TENT | 43.4% | 48.5% | 24.4% | 72.7% | 47.2% | -2.8 | -7.2 | 0.5% | 52.1% | 2.54 |

Gains in accuracy points. Collapse rate = share of predictions in the single most common class (healthy is about 1% or less). Entropy = mean prediction entropy (TENT's loss; max ln 1000 = 6.91).

### E2 Classification metrics (macro precision, recall, F1)

| model | method | corruption | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|
| resnet50 | No adaptation | snow | 16.9% | 33.8% | 16.8% | 18.4% |
| resnet50 | No adaptation | frost | 23.6% | 41.8% | 23.5% | 25.3% |
| resnet50 | No adaptation | fog | 24.6% | 45.0% | 24.4% | 26.7% |
| resnet50 | No adaptation | brightness | 59.3% | 64.6% | 59.4% | 58.9% |
| resnet50 | Norm | snow | 34.3% | 38.8% | 34.3% | 33.7% |
| resnet50 | Norm | frost | 32.9% | 38.6% | 32.8% | 32.7% |
| resnet50 | Norm | fog | 48.2% | 50.8% | 48.1% | 47.2% |
| resnet50 | Norm | brightness | 65.2% | 66.4% | 65.1% | 64.2% |
| resnet50 | TENT | snow | 40.6% | 43.5% | 40.4% | 39.5% |
| resnet50 | TENT | frost | 37.4% | 41.7% | 37.3% | 36.9% |
| resnet50 | TENT | fog | 53.4% | 55.1% | 53.4% | 52.2% |
| resnet50 | TENT | brightness | 66.3% | 67.3% | 66.2% | 65.2% |
| resnet50full | No adaptation | snow | 16.6% | 41.5% | 16.6% | 19.0% |
| resnet50full | No adaptation | frost | 23.1% | 48.1% | 23.1% | 26.0% |
| resnet50full | No adaptation | fog | 24.0% | 50.8% | 24.0% | 27.4% |
| resnet50full | No adaptation | brightness | 59.1% | 64.3% | 59.1% | 59.4% |
| resnet50full | Norm | snow | 34.3% | 38.6% | 34.3% | 34.5% |
| resnet50full | Norm | frost | 33.0% | 38.6% | 33.0% | 33.7% |
| resnet50full | Norm | fog | 47.9% | 50.5% | 47.9% | 47.9% |
| resnet50full | Norm | brightness | 65.2% | 66.1% | 65.2% | 65.0% |
| resnet50full | TENT | snow | 47.2% | 49.0% | 47.2% | 47.0% |
| resnet50full | TENT | frost | 41.1% | 44.6% | 41.1% | 41.4% |
| resnet50full | TENT | fog | 57.4% | 58.6% | 57.4% | 57.2% |
| resnet50full | TENT | brightness | 67.4% | 68.0% | 67.4% | 67.1% |
| levit | No adaptation | snow | 40.5% | 56.6% | 40.4% | 42.2% |
| levit | No adaptation | frost | 40.2% | 57.9% | 40.0% | 42.4% |
| levit | No adaptation | fog | 48.3% | 62.1% | 48.0% | 49.8% |
| levit | No adaptation | brightness | 71.5% | 74.2% | 71.5% | 70.6% |
| levit | Norm | snow | 44.0% | 47.0% | 44.0% | 43.0% |
| levit | Norm | frost | 46.7% | 50.9% | 46.7% | 46.3% |
| levit | Norm | fog | 54.8% | 57.1% | 54.6% | 53.2% |
| levit | Norm | brightness | 72.4% | 73.2% | 72.5% | 71.4% |
| levit | TENT | snow | 44.8% | 47.6% | 44.8% | 43.8% |
| levit | TENT | frost | 46.9% | 50.8% | 46.8% | 46.4% |
| levit | TENT | fog | 26.7% | 30.9% | 26.6% | 25.7% |
| levit | TENT | brightness | 72.4% | 73.2% | 72.5% | 71.4% |
| levitfull | No adaptation | snow | 40.9% | 59.1% | 40.9% | 43.8% |
| levitfull | No adaptation | frost | 39.6% | 59.4% | 39.6% | 43.0% |
| levitfull | No adaptation | fog | 48.3% | 64.0% | 48.3% | 51.2% |
| levitfull | No adaptation | brightness | 71.3% | 74.0% | 71.3% | 71.2% |
| levitfull | Norm | snow | 44.4% | 47.4% | 44.4% | 44.5% |
| levitfull | Norm | frost | 46.5% | 50.6% | 46.5% | 47.1% |
| levitfull | Norm | fog | 54.3% | 56.7% | 54.3% | 53.9% |
| levitfull | Norm | brightness | 72.4% | 72.9% | 72.4% | 72.0% |
| levitfull | TENT | snow | 43.4% | 45.8% | 43.4% | 43.3% |
| levitfull | TENT | frost | 48.5% | 51.5% | 48.5% | 48.7% |
| levitfull | TENT | fog | 24.4% | 27.4% | 24.4% | 23.8% |
| levitfull | TENT | brightness | 72.7% | 73.2% | 72.7% | 72.3% |

Macro = per class, averaged over the classes present. Recall tracks accuracy here (about 10 images per class); precision drops when predictions pile onto a few classes.

### Model size

| model | parameters | adapted by TENT | share adapted | normalization layers | parameter MB |
|---|---|---|---|---|---|
| resnet50 | 25.6M | 53,120 | 0.21% | 53 BatchNorm2d | 97 |
| resnet50full | 25.6M | 53,120 | 0.21% | 53 BatchNorm2d | 97 |
| levit | 18.9M | 73,152 | 0.39% | 60 BatchNorm1d, 4 BatchNorm2d | 72 |
| levitfull | 18.9M | 73,152 | 0.39% | 60 BatchNorm1d, 4 BatchNorm2d | 72 |

## E3 Batch-size sweep (Figure 1)

| model | method | bs 1 | bs 2 | bs 4 | bs 16 | bs 64 |
|---|---|---|---|---|---|---|
| resnet50 | No adaptation | 31.1% | 31.1% | 31.1% | 31.1% | 31.1% |
| resnet50 | Norm | 0.2% (66.5%) | 11.8% (3.1%) | 30.0% (0.7%) | 42.6% (0.4%) | 45.2% (0.4%) |
| resnet50 | TENT | 0.2% (65.4%) | 11.9% (2.9%) | 32.2% (0.6%) | 46.8% (0.4%) | 49.4% (0.4%) |
| levit | No adaptation | 50.1% | 50.1% | 50.1% | 50.1% | 50.1% |
| levit | Norm | 0.1% (100.0%) | 9.6% (1.4%) | 32.3% (1.1%) | 50.8% (0.5%) | 54.5% (0.5%) |
| levit | TENT | 0.1% (100.0%) | 9.9% (1.5%) | 32.7% (1.1%) | 51.1% (0.5%) | 47.7% (0.5%) |

Cells: mean accuracy (collapse rate). No adaptation does not depend on batch size (E2's run). All runs are TENT as published, except batch 1 on models with BatchNorm after pooling (LeViT), which needs the head fix.

## E4 Cost (Table 2)

| model | method | batch | plain ms | prediction ms | total ms | p95 ms | fwd / bwd / step ms | images/s plain / adapt | peak MB plain / adapt | activation MB |
|---|---|---|---|---|---|---|---|---|---|---|
| resnet50 | No adaptation | 1 | 10.14 | 8.18 | 8.18 | 10.43 | 0.00 / 0.00 / 0.00 | 99 / 122 | 253 / 253 | 11 |
| resnet50 | Norm | 1 | 7.42 | 11.25 | 11.25 | 11.65 | 0.00 / 0.00 / 0.00 | 135 / 89 | 353 / 353 | 11 |
| resnet50 | TENT | 1 | 8.17 | 19.36 | 35.97 | 42.29 | 19.36 / 14.70 / 1.00 | 122 / 28 | 352 / 440 | 90 |
| resnet50 | No adaptation | 64 | 87.01 | 87.21 | 87.21 | 87.23 | 0.00 / 0.00 / 0.00 | 736 / 734 | 1396 / 1396 | 637 |
| resnet50 | Norm | 64 | 87.36 | 94.13 | 94.13 | 94.39 | 0.00 / 0.00 / 0.00 | 733 / 680 | 1496 / 1496 | 637 |
| resnet50 | TENT | 64 | 87.32 | 93.96 | 215.07 | 216.99 | 93.96 / 119.01 / 0.98 | 733 / 298 | 1495 / 6138 | 5272 |
| levit | No adaptation | 1 | 15.88 | 15.81 | 15.81 | 19.40 | 0.00 / 0.00 / 0.00 | 63 / 63 | 200 / 203 | 5 |
| levit | Norm | 1 | 19.14 | 17.35 | 17.35 | 20.13 | 0.00 / 0.00 / 0.00 | 52 / 58 | 274 / 277 | 5 |
| levit | TENT | 1 | 18.79 | 22.58 | 56.22 | 69.92 | 22.58 / 30.74 / 1.31 | 53 / 18 | 273 / 309 | 29 |
| levit | No adaptation | 64 | 35.24 | 35.47 | 35.47 | 35.69 | 0.00 / 0.00 / 0.00 | 1816 / 1804 | 2561 / 2564 | 196 |
| levit | Norm | 64 | 35.29 | 37.98 | 37.98 | 38.27 | 0.00 / 0.00 / 0.00 | 1814 / 1685 | 2636 / 2639 | 196 |
| levit | TENT | 64 | 35.22 | 37.42 | 97.54 | 105.56 | 37.42 / 57.48 / 1.29 | 1817 / 656 | 2635 / 4273 | 1822 |

## E6 Failure cases

Over the batch-64 stream (E2), first → last 500-image window

| model | method | corruption | accuracy | entropy | collapse |
|---|---|---|---|---|---|
| resnet50 | No adaptation | snow | 16.8% → 16.2% | 3.13 → 3.03 | 15.2% → 15.2% |
| resnet50 | No adaptation | frost | 22.8% → 26.2% | 2.99 → 3.01 | 4.8% → 4.2% |
| resnet50 | No adaptation | fog | 24.6% → 25.4% | 2.71 → 2.72 | 9.8% → 12.6% |
| resnet50 | No adaptation | brightness | 58.2% → 56.6% | 1.55 → 1.58 | 1.0% → 1.0% |
| resnet50 | Norm | snow | 35.4% → 31.8% | 3.37 → 3.41 | 1.4% → 1.0% |
| resnet50 | Norm | frost | 31.6% → 30.6% | 3.54 → 3.43 | 1.2% → 1.0% |
| resnet50 | Norm | fog | 49.2% → 48.0% | 2.72 → 2.76 | 0.8% → 1.2% |
| resnet50 | Norm | brightness | 61.8% → 62.2% | 1.55 → 1.54 | 0.8% → 1.0% |
| resnet50 | TENT | snow | 35.4% → 43.8% | 3.36 → 2.38 | 1.4% → 0.8% |
| resnet50 | TENT | frost | 32.0% → 36.8% | 3.53 → 2.55 | 1.2% → 1.0% |
| resnet50 | TENT | fog | 49.8% → 56.4% | 2.71 → 1.80 | 1.0% → 0.8% |
| resnet50 | TENT | brightness | 62.0% → 64.6% | 1.55 → 1.32 | 0.8% → 1.0% |
| resnet50full | No adaptation | snow | 16.8% → 19.8% | 3.13 → 2.96 | 15.2% → 13.0% |
| resnet50full | No adaptation | frost | 22.8% → 24.6% | 2.99 → 2.93 | 4.8% → 5.4% |
| resnet50full | No adaptation | fog | 24.6% → 28.4% | 2.71 → 2.72 | 9.8% → 9.8% |
| resnet50full | No adaptation | brightness | 58.2% → 62.8% | 1.55 → 1.48 | 1.0% → 1.0% |
| resnet50full | Norm | snow | 35.4% → 36.0% | 3.37 → 3.31 | 1.4% → 0.8% |
| resnet50full | Norm | frost | 31.6% → 36.0% | 3.54 → 3.32 | 1.2% → 1.2% |
| resnet50full | Norm | fog | 49.2% → 54.2% | 2.72 → 2.54 | 0.8% → 0.8% |
| resnet50full | Norm | brightness | 61.8% → 71.0% | 1.55 → 1.36 | 0.8% → 0.8% |
| resnet50full | TENT | snow | 35.4% → 52.2% | 3.36 → 1.63 | 1.4% → 0.8% |
| resnet50full | TENT | frost | 32.0% → 45.8% | 3.53 → 1.79 | 1.2% → 1.2% |
| resnet50full | TENT | fog | 49.8% → 63.4% | 2.71 → 1.27 | 1.0% → 0.8% |
| resnet50full | TENT | brightness | 62.0% → 73.0% | 1.55 → 0.97 | 0.8% → 0.8% |
| levit | No adaptation | snow | 40.0% → 39.6% | 2.36 → 2.28 | 7.4% → 9.4% |
| levit | No adaptation | frost | 37.6% → 40.4% | 2.31 → 2.26 | 5.2% → 4.4% |
| levit | No adaptation | fog | 50.0% → 47.0% | 2.10 → 2.14 | 4.6% → 5.4% |
| levit | No adaptation | brightness | 70.4% → 67.8% | 1.08 → 1.12 | 0.8% → 0.8% |
| levit | Norm | snow | 42.4% → 45.2% | 3.24 → 3.32 | 0.8% → 1.6% |
| levit | Norm | frost | 43.6% → 45.8% | 3.36 → 3.21 | 1.2% → 1.8% |
| levit | Norm | fog | 52.2% → 54.4% | 2.79 → 2.56 | 0.8% → 0.8% |
| levit | Norm | brightness | 71.8% → 70.6% | 1.31 → 1.35 | 0.8% → 0.8% |
| levit | TENT | snow | 42.2% → 47.0% | 3.24 → 3.01 | 0.8% → 0.8% |
| levit | TENT | frost | 43.6% → 46.0% | 3.35 → 2.94 | 1.2% → 1.6% |
| levit | TENT | fog | 50.6% → 22.6% | 2.81 → 4.12 | 0.8% → 1.0% |
| levit | TENT | brightness | 71.8% → 71.6% | 1.31 → 1.25 | 0.8% → 0.8% |
| levitfull | No adaptation | snow | 40.0% → 44.0% | 2.36 → 2.27 | 7.4% → 8.0% |
| levitfull | No adaptation | frost | 37.6% → 42.8% | 2.31 → 2.21 | 5.2% → 4.2% |
| levitfull | No adaptation | fog | 50.0% → 52.6% | 2.10 → 1.95 | 4.6% → 6.6% |
| levitfull | No adaptation | brightness | 70.4% → 75.2% | 1.08 → 1.05 | 0.8% → 1.0% |
| levitfull | Norm | snow | 42.4% → 48.2% | 3.24 → 3.10 | 0.8% → 1.0% |
| levitfull | Norm | frost | 43.6% → 50.6% | 3.36 → 3.14 | 1.2% → 1.2% |
| levitfull | Norm | fog | 52.2% → 60.4% | 2.79 → 2.49 | 0.8% → 0.8% |
| levitfull | Norm | brightness | 71.8% → 75.8% | 1.31 → 1.24 | 0.8% → 0.8% |
| levitfull | TENT | snow | 42.2% → 42.4% | 3.24 → 2.24 | 0.8% → 1.0% |
| levitfull | TENT | frost | 43.6% → 55.2% | 3.35 → 2.04 | 1.2% → 1.0% |
| levitfull | TENT | fog | 50.6% → 26.0% | 2.81 → 3.40 | 0.8% → 1.2% |
| levitfull | TENT | brightness | 71.8% → 76.8% | 1.31 → 0.90 | 0.8% → 0.8% |

Collapse at batch 1 (E3), per 500-image window

| model | corruption | first window | last window | max |
|---|---|---|---|---|
| resnet50 | snow | 69.4% | 66.0% | 74.6% |
| resnet50 | frost | 76.8% | 76.8% | 81.6% |
| resnet50 | fog | 62.6% | 56.4% | 69.6% |
| resnet50 | brightness | 52.2% | 49.2% | 56.2% |
| levit | snow | 100.0% | 100.0% | 100.0% |
| levit | frost | 100.0% | 100.0% | 100.0% |
| levit | fog | 100.0% | 100.0% | 100.0% |
| levit | brightness | 100.0% | 100.0% | 100.0% |

Failure-case images (Figure 3): `python analysis/qualitative.py --source-dir outputs/<model>_e2_source --adapted-dir outputs/<model>_e2_tent` (or an `_e3_tent_bs1` run).

## E7 BatchNorm statistics by stage (Figure 4)

| model | corruption | stage | layers | shift mean | shift var | noise bs 1 | noise bs 4 | noise bs 16 | noise bs 64 |
|---|---|---|---|---|---|---|---|---|---|
| resnet50 | snow | bn1 | 1 | 0.458 | 0.647 | 0.126 | 0.065 | 0.034 | 0.018 |
| resnet50 | snow | layer1.0 | 4 | 0.710 | 0.353 | 0.283 | 0.142 | 0.072 | 0.036 |
| resnet50 | snow | layer1.1 | 3 | 0.368 | 0.274 | 0.262 | 0.134 | 0.065 | 0.033 |
| resnet50 | snow | layer1.2 | 3 | 0.104 | 0.118 | 0.156 | 0.076 | 0.037 | 0.017 |
| resnet50 | snow | layer2.0 | 4 | 0.183 | 0.162 | 0.222 | 0.112 | 0.055 | 0.026 |
| resnet50 | snow | layer2.1 | 3 | 0.334 | 0.526 | 0.186 | 0.097 | 0.050 | 0.024 |
| resnet50 | snow | layer2.2 | 3 | 0.166 | 0.218 | 0.195 | 0.099 | 0.049 | 0.024 |
| resnet50 | snow | layer2.3 | 3 | 0.110 | 0.176 | 0.140 | 0.071 | 0.035 | 0.017 |
| resnet50 | snow | layer3.0 | 4 | 0.215 | 0.245 | 0.224 | 0.113 | 0.056 | 0.027 |
| resnet50 | snow | layer3.1 | 3 | 0.275 | 0.302 | 0.242 | 0.123 | 0.061 | 0.030 |
| resnet50 | snow | layer3.2 | 3 | 0.168 | 0.215 | 0.247 | 0.122 | 0.061 | 0.028 |
| resnet50 | snow | layer3.3 | 3 | 0.165 | 0.306 | 0.188 | 0.094 | 0.048 | 0.023 |
| resnet50 | snow | layer3.4 | 3 | 0.184 | 0.377 | 0.191 | 0.096 | 0.048 | 0.023 |
| resnet50 | snow | layer3.5 | 3 | 0.199 | 0.401 | 0.195 | 0.099 | 0.050 | 0.024 |
| resnet50 | snow | layer4.0 | 4 | 0.235 | 0.335 | 0.237 | 0.120 | 0.060 | 0.030 |
| resnet50 | snow | layer4.1 | 3 | 0.250 | 0.476 | 0.284 | 0.144 | 0.073 | 0.036 |
| resnet50 | snow | layer4.2 | 3 | 0.251 | 0.389 | 0.342 | 0.174 | 0.088 | 0.044 |
| resnet50 | frost | bn1 | 1 | 0.406 | 0.472 | 0.196 | 0.097 | 0.046 | 0.025 |
| resnet50 | frost | layer1.0 | 4 | 0.575 | 0.580 | 0.273 | 0.133 | 0.063 | 0.034 |
| resnet50 | frost | layer1.1 | 3 | 0.280 | 0.433 | 0.168 | 0.085 | 0.041 | 0.023 |
| resnet50 | frost | layer1.2 | 3 | 0.084 | 0.199 | 0.067 | 0.035 | 0.017 | 0.009 |
| resnet50 | frost | layer2.0 | 4 | 0.164 | 0.281 | 0.133 | 0.068 | 0.033 | 0.018 |
| resnet50 | frost | layer2.1 | 3 | 0.325 | 0.395 | 0.264 | 0.134 | 0.065 | 0.034 |
| resnet50 | frost | layer2.2 | 3 | 0.163 | 0.371 | 0.138 | 0.071 | 0.035 | 0.018 |
| resnet50 | frost | layer2.3 | 3 | 0.086 | 0.263 | 0.089 | 0.046 | 0.023 | 0.012 |
| resnet50 | frost | layer3.0 | 4 | 0.177 | 0.377 | 0.172 | 0.087 | 0.043 | 0.022 |
| resnet50 | frost | layer3.1 | 3 | 0.245 | 0.455 | 0.214 | 0.108 | 0.053 | 0.026 |
| resnet50 | frost | layer3.2 | 3 | 0.134 | 0.337 | 0.150 | 0.076 | 0.038 | 0.019 |
| resnet50 | frost | layer3.3 | 3 | 0.153 | 0.432 | 0.151 | 0.077 | 0.038 | 0.019 |
| resnet50 | frost | layer3.4 | 3 | 0.182 | 0.483 | 0.163 | 0.082 | 0.041 | 0.020 |
| resnet50 | frost | layer3.5 | 3 | 0.201 | 0.514 | 0.178 | 0.090 | 0.045 | 0.022 |
| resnet50 | frost | layer4.0 | 4 | 0.218 | 0.399 | 0.230 | 0.116 | 0.058 | 0.029 |
| resnet50 | frost | layer4.1 | 3 | 0.236 | 0.438 | 0.296 | 0.150 | 0.075 | 0.037 |
| resnet50 | frost | layer4.2 | 3 | 0.199 | 0.395 | 0.342 | 0.175 | 0.087 | 0.043 |
| resnet50 | fog | bn1 | 1 | 0.069 | 1.948 | 0.080 | 0.040 | 0.020 | 0.010 |
| resnet50 | fog | layer1.0 | 4 | 0.246 | 1.373 | 0.121 | 0.060 | 0.030 | 0.016 |
| resnet50 | fog | layer1.1 | 3 | 0.167 | 0.796 | 0.111 | 0.057 | 0.028 | 0.014 |
| resnet50 | fog | layer1.2 | 3 | 0.086 | 0.580 | 0.050 | 0.025 | 0.013 | 0.006 |
| resnet50 | fog | layer2.0 | 4 | 0.130 | 0.655 | 0.088 | 0.045 | 0.023 | 0.011 |
| resnet50 | fog | layer2.1 | 3 | 0.248 | 1.100 | 0.117 | 0.062 | 0.032 | 0.015 |
| resnet50 | fog | layer2.2 | 3 | 0.165 | 0.608 | 0.106 | 0.054 | 0.027 | 0.014 |
| resnet50 | fog | layer2.3 | 3 | 0.109 | 0.334 | 0.084 | 0.043 | 0.022 | 0.010 |
| resnet50 | fog | layer3.0 | 4 | 0.180 | 0.495 | 0.141 | 0.073 | 0.037 | 0.018 |
| resnet50 | fog | layer3.1 | 3 | 0.229 | 0.509 | 0.190 | 0.097 | 0.049 | 0.023 |
| resnet50 | fog | layer3.2 | 3 | 0.140 | 0.362 | 0.146 | 0.074 | 0.037 | 0.018 |
| resnet50 | fog | layer3.3 | 3 | 0.156 | 0.336 | 0.162 | 0.082 | 0.042 | 0.020 |
| resnet50 | fog | layer3.4 | 3 | 0.164 | 0.411 | 0.170 | 0.087 | 0.044 | 0.021 |
| resnet50 | fog | layer3.5 | 3 | 0.203 | 0.539 | 0.179 | 0.091 | 0.046 | 0.022 |
| resnet50 | fog | layer4.0 | 4 | 0.206 | 0.364 | 0.218 | 0.111 | 0.056 | 0.027 |
| resnet50 | fog | layer4.1 | 3 | 0.227 | 0.374 | 0.292 | 0.149 | 0.076 | 0.036 |
| resnet50 | fog | layer4.2 | 3 | 0.210 | 0.339 | 0.342 | 0.175 | 0.089 | 0.044 |
| resnet50 | brightness | bn1 | 1 | 0.395 | 0.352 | 0.272 | 0.146 | 0.075 | 0.032 |
| resnet50 | brightness | layer1.0 | 4 | 0.554 | 0.341 | 0.282 | 0.145 | 0.076 | 0.036 |
| resnet50 | brightness | layer1.1 | 3 | 0.231 | 0.206 | 0.229 | 0.118 | 0.060 | 0.029 |
| resnet50 | brightness | layer1.2 | 3 | 0.040 | 0.130 | 0.100 | 0.052 | 0.026 | 0.013 |
| resnet50 | brightness | layer2.0 | 4 | 0.107 | 0.122 | 0.186 | 0.097 | 0.049 | 0.023 |
| resnet50 | brightness | layer2.1 | 3 | 0.296 | 0.337 | 0.365 | 0.189 | 0.096 | 0.043 |
| resnet50 | brightness | layer2.2 | 3 | 0.105 | 0.135 | 0.198 | 0.102 | 0.052 | 0.026 |
| resnet50 | brightness | layer2.3 | 3 | 0.053 | 0.082 | 0.121 | 0.063 | 0.032 | 0.016 |
| resnet50 | brightness | layer3.0 | 4 | 0.122 | 0.107 | 0.216 | 0.111 | 0.057 | 0.028 |
| resnet50 | brightness | layer3.1 | 3 | 0.181 | 0.139 | 0.270 | 0.138 | 0.069 | 0.033 |
| resnet50 | brightness | layer3.2 | 3 | 0.066 | 0.081 | 0.190 | 0.096 | 0.049 | 0.024 |
| resnet50 | brightness | layer3.3 | 3 | 0.071 | 0.097 | 0.203 | 0.103 | 0.052 | 0.025 |
| resnet50 | brightness | layer3.4 | 3 | 0.079 | 0.118 | 0.220 | 0.112 | 0.056 | 0.028 |
| resnet50 | brightness | layer3.5 | 3 | 0.078 | 0.096 | 0.248 | 0.126 | 0.062 | 0.031 |
| resnet50 | brightness | layer4.0 | 4 | 0.139 | 0.091 | 0.275 | 0.140 | 0.070 | 0.035 |
| resnet50 | brightness | layer4.1 | 3 | 0.120 | 0.103 | 0.354 | 0.181 | 0.091 | 0.045 |
| resnet50 | brightness | layer4.2 | 3 | 0.100 | 0.080 | 0.406 | 0.208 | 0.105 | 0.052 |
| levit | snow | stem | 4 | 0.195 | 0.536 | 0.181 | 0.092 | 0.046 | 0.022 |
| levit | snow | stages.0 | 16 | 0.256 | 0.288 | 0.255 | 0.130 | 0.065 | 0.032 |
| levit | snow | stages.1 | 21 | 0.244 | 0.287 | 0.284 | 0.144 | 0.073 | 0.036 |
| levit | snow | stages.2 | 21 | 0.198 | 0.292 | 0.352 | 0.178 | 0.090 | 0.044 |
| levit | snow | head | 1 | 0.283 | 0.216 | 0.718 | 0.360 | 0.180 | 0.089 |
| levit | snow | head_dist | 1 | 0.283 | 0.216 | 0.718 | 0.360 | 0.180 | 0.089 |
| levit | frost | stem | 4 | 0.204 | 0.559 | 0.155 | 0.079 | 0.038 | 0.020 |
| levit | frost | stages.0 | 16 | 0.235 | 0.423 | 0.204 | 0.103 | 0.051 | 0.026 |
| levit | frost | stages.1 | 21 | 0.220 | 0.360 | 0.273 | 0.137 | 0.068 | 0.034 |
| levit | frost | stages.2 | 21 | 0.203 | 0.296 | 0.356 | 0.179 | 0.090 | 0.045 |
| levit | frost | head | 1 | 0.262 | 0.202 | 0.724 | 0.362 | 0.181 | 0.090 |
| levit | frost | head_dist | 1 | 0.262 | 0.202 | 0.724 | 0.362 | 0.181 | 0.090 |
| levit | fog | stem | 4 | 0.191 | 1.758 | 0.075 | 0.039 | 0.020 | 0.010 |
| levit | fog | stages.0 | 16 | 0.262 | 0.592 | 0.166 | 0.085 | 0.043 | 0.020 |
| levit | fog | stages.1 | 21 | 0.238 | 0.301 | 0.275 | 0.139 | 0.071 | 0.033 |
| levit | fog | stages.2 | 21 | 0.201 | 0.313 | 0.346 | 0.175 | 0.089 | 0.043 |
| levit | fog | head | 1 | 0.341 | 0.261 | 0.704 | 0.352 | 0.177 | 0.086 |
| levit | fog | head_dist | 1 | 0.341 | 0.261 | 0.704 | 0.352 | 0.177 | 0.086 |
| levit | brightness | stem | 4 | 0.170 | 0.448 | 0.202 | 0.106 | 0.054 | 0.025 |
| levit | brightness | stages.0 | 16 | 0.177 | 0.217 | 0.250 | 0.128 | 0.065 | 0.031 |
| levit | brightness | stages.1 | 21 | 0.153 | 0.177 | 0.311 | 0.157 | 0.079 | 0.039 |
| levit | brightness | stages.2 | 21 | 0.127 | 0.144 | 0.395 | 0.200 | 0.101 | 0.049 |
| levit | brightness | head | 1 | 0.138 | 0.178 | 0.732 | 0.366 | 0.183 | 0.090 |
| levit | brightness | head_dist | 1 | 0.138 | 0.178 | 0.732 | 0.366 | 0.183 | 0.090 |

Shift = distance between training and weather statistics (mean, and variance); noise = distance between one batch's statistics and the whole weather split's. Units: the training standard deviation, averaged over the stage's layers. Figure 4 (analysis/plots.py) shows it layer by layer.

## E8 Learning-rate sensitivity (Figure 5)

| model | lr | snow | frost | fog | brightness | mean | gain vs no adapt. | gain vs Norm | collapse |
|---|---|---|---|---|---|---|---|---|---|
| resnet50 | 1e-05 | 34.7% | 33.2% | 48.6% | 65.3% | 45.5% | +14.4 | +0.3 | 0.4% |
| resnet50 | 2.5e-05 | 35.3% | 33.6% | 49.2% | 65.4% | 45.9% | +14.8 | +0.7 | 0.4% |
| resnet50 | 0.0001 | 37.7% | 35.3% | 51.0% | 65.8% | 47.5% | +16.4 | +2.3 | 0.4% |
| resnet50 | 0.00025 | 40.6% | 37.4% | 53.4% | 66.3% | 49.4% | +18.3 | +4.2 | 0.4% |
| resnet50 | 0.001 | 46.3% | 40.0% | 56.7% | 67.3% | 52.6% | +21.5 | +7.4 | 0.5% |
| levit | 1e-05 | 44.2% | 46.8% | 30.9% | 72.4% | 48.6% | -1.6 | -5.9 | 0.5% |
| levit | 2.5e-05 | 43.7% | 46.8% | 36.5% | 72.4% | 49.8% | -0.3 | -4.7 | 0.5% |
| levit | 0.0001 | 44.2% | 46.8% | 29.7% | 72.4% | 48.3% | -1.8 | -6.2 | 0.5% |
| levit | 0.00025 | 44.8% | 46.9% | 26.7% | 72.4% | 47.7% | -2.4 | -6.8 | 0.5% |
| levit | 0.001 | 46.1% | 47.9% | 4.0% | 72.5% | 42.6% | -7.5 | -11.9 | 0.8% |

TENT at batch 64. Gains in accuracy points against E2's no adaptation and Norm.

## E9 Gradient size per update

| model | corruption | grad first | grad mean | grad max | update mean | accuracy |
|---|---|---|---|---|---|---|
| resnet50 | snow | 5.8 | 5.95 | 10.4 | 0.00512 | 40.6% |
| resnet50 | frost | 6.55 | 6.16 | 9.71 | 0.00504 | 37.4% |
| resnet50 | fog | 6.03 | 5.58 | 8.29 | 0.00482 | 53.4% |
| resnet50 | brightness | 3.65 | 3.77 | 7.25 | 0.00277 | 66.3% |
| levit | snow | 2.3 | 4.91 | 340 | 0.00739 | 44.8% |
| levit | frost | 2.26 | 2.07 | 3.63 | 0.0023 | 46.9% |
| levit | fog | 1.28e+04 | 251 | 1.28e+04 | 0.322 | 26.7% |
| levit | brightness | 1.12 | 1.28 | 7.29 | 0.00145 | 72.4% |

L2 norm over all adapted parameters: of the gradient before each step, and of the change each step made. Per-update values are in the run's predictions files (`grad_norm`, `update_norm`).

## E10 Head-fix ablation

| model | method | batch | as published | head fix on | fog, as published | fog, head fix on |
|---|---|---|---|---|---|---|
| levit | Norm | 2 | 9.6% | 12.0% | 8.8% | 11.1% |
| levit | Norm | 4 | 32.3% | 32.8% | 32.5% | 32.8% |
| levit | Norm | 16 | 50.8% | 50.8% | 51.5% | 51.7% |
| levit | Norm | 64 | 54.5% | 54.5% | 54.8% | 54.9% |
| levit | TENT | 2 | 9.9% | 12.1% | 9.5% | 11.2% |
| levit | TENT | 4 | 32.7% | 32.9% | 33.0% | 33.1% |
| levit | TENT | 16 | 51.1% | 50.6% | 51.3% | 49.9% |
| levit | TENT | 64 | 47.7% | 41.3% | 26.7% | 1.3% |

As published = E3 (head fix off). At batch 1 TENT cannot run without the head fix (PyTorch raises an error), so E3's batch-1 runs use it and there is nothing to compare.

## E11 Confidence-shortcut test

_No E11 runs found yet._

## Optional: E12 Severity sweep

_No optional E12 runs found yet._

## Optional: E13 Seed repeats

_No optional E13 runs found yet._

## Optional: A Which layers matter

_No optional A runs found yet._