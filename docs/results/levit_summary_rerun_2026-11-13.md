# Results summary

## E1 Correctness check (batch 64, check slice)

| model | method | snow | frost | fog | brightness | beats source on snow/frost/fog |
|---|---|---|---|---|---|---|
| levit | Norm | 39.3% → 42.7% | 40.4% → 45.9% | 48.3% → 53.9% | 70.0% → 71.6% | pass |
| levit | TENT | 39.3% → 42.8% | 40.4% → 45.8% | 48.3% → 37.9% | 70.0% → 71.6% | **CHECK** |

Pass = beats no adaptation on snow, frost and fog. Brightness is expected to barely change.

## E2 Main comparison, batch 64 (Table 1)

| model | method | snow | frost | fog | brightness | mean | gain vs no adapt. | gain vs Norm | collapse | confidence | entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| levit | No adaptation | 40.5% | 40.2% | 48.3% | 71.5% | 50.1% |  |  | 4.4% | 61.3% | 1.94 |
| levit | Norm | 44.0% | 46.7% | 54.8% | 72.4% | 54.5% | +4.4 |  | 0.5% | 52.5% | 2.60 |
| levit | TENT | 44.8% | 46.9% | 26.7% | 72.4% | 47.7% | -2.4 | -6.8 | 0.5% | 48.0% | 2.86 |

Gains in accuracy points. Collapse rate = share of predictions in the single most common class (healthy is about 1% or less). Entropy = mean prediction entropy (TENT's loss; max ln 1000 = 6.91).

### E2 Classification metrics (macro precision, recall, F1)

| model | method | corruption | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|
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

Macro = per class, averaged over the classes present. Recall tracks accuracy here (about 10 images per class); precision drops when predictions pile onto a few classes.

### Model size

| model | parameters | adapted by TENT | share adapted | normalization layers | parameter MB |
|---|---|---|---|---|---|
| levit | 18.9M | 73,152 | 0.39% | 60 BatchNorm1d, 4 BatchNorm2d | 72 |

## E3 Batch-size sweep (Figure 1)

| model | method | bs 1 | bs 2 | bs 4 | bs 16 | bs 64 |
|---|---|---|---|---|---|---|
| levit | No adaptation | 50.1% | 50.1% | 50.1% | 50.1% | 50.1% |
| levit | Norm | 0.1% (100.0%) | 9.6% (1.4%) | 32.3% (1.1%) | 50.8% (0.5%) | 54.5% (0.5%) |
| levit | TENT | 0.1% (100.0%) | 9.9% (1.5%) | 32.7% (1.1%) | 51.1% (0.5%) | 47.7% (0.5%) |

Cells: mean accuracy (collapse rate). No adaptation does not depend on batch size (E2's run). All runs are TENT as published, except batch 1 on models with BatchNorm after pooling (LeViT), which needs the head fix.

## E4 Cost (Table 2)

| model | method | batch | plain ms | prediction ms | total ms | p95 ms | fwd / bwd / step ms | images/s plain / adapt | peak MB plain / adapt | activation MB |
|---|---|---|---|---|---|---|---|---|---|---|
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

Collapse at batch 1 (E3), per 500-image window

| model | corruption | first window | last window | max |
|---|---|---|---|---|
| levit | snow | 100.0% | 100.0% | 100.0% |
| levit | frost | 100.0% | 100.0% | 100.0% |
| levit | fog | 100.0% | 100.0% | 100.0% |
| levit | brightness | 100.0% | 100.0% | 100.0% |

Failure-case images (Figure 3): `python analysis/qualitative.py --source-dir outputs/<model>_e2_source --adapted-dir outputs/<model>_e2_tent` (or an `_e3_tent_bs1` run).

## E7 BatchNorm statistics by stage (Figure 4)

| model | corruption | stage | layers | shift mean | shift var | noise bs 1 | noise bs 4 | noise bs 16 | noise bs 64 |
|---|---|---|---|---|---|---|---|---|---|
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
| levit | 1e-05 | 44.2% | 46.8% | 30.9% | 72.4% | 48.6% | -1.6 | -5.9 | 0.5% |
| levit | 2.5e-05 | 43.7% | 46.8% | 36.5% | 72.4% | 49.8% | -0.3 | -4.7 | 0.5% |
| levit | 0.0001 | 44.2% | 46.8% | 29.7% | 72.4% | 48.3% | -1.8 | -6.2 | 0.5% |
| levit | 0.00025 | 44.8% | 46.9% | 26.7% | 72.4% | 47.7% | -2.4 | -6.8 | 0.5% |
| levit | 0.001 | 46.1% | 47.9% | 4.0% | 72.5% | 42.6% | -7.5 | -11.9 | 0.8% |

TENT at batch 64. Gains in accuracy points against E2's no adaptation and Norm.

## E9 Gradient size per update

| model | corruption | grad first | grad mean | grad max | update mean | accuracy |
|---|---|---|---|---|---|---|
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
