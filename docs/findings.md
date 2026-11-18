# Findings log: How TENT Behaves on Newer Architectures

Every result we get goes here as we get it, numbers included, so the report's results, failure cases
and discussion are written from this file rather than from memory or chat logs. The plan is in
[project_plan_TENT_only.md](project_plan_TENT_only.md); this file records what actually happened.

## How to add an entry

- One section per experiment (or per debugging investigation), newest at the bottom of its group.
- For each run, write down: the run name (the folder under `outputs/`), the model, the method, the
  batch size, the number of images, and anything changed with `--set`.
- Paste the numbers: per-corruption error, mean error, collapse rate, ms/batch, peak MB. Write *error*
  (lower is better) unless a column says accuracy.
- Keep **Measured** (what the numbers say) apart from **Interpretation** (what we think it means), and
  list what is still open.
- Note the date, and who ran it.

## Shared setup (unless an entry says otherwise)

| Setting | Value |
|---|---|
| Data | ImageNet-C weather (snow, frost, fog, brightness), severity 5, the full 50,000 images per corruption on disk |
| Image order | seeded shuffle, `runtime.seed=0`. Test subset = the first 10,000 images; E1's check slice = the first 2,048 |
| Models | `levit_256.fb_dist_in1k` (64 BatchNorm layers); ResNet-50, ConvNeXt-Tiny and ViT-B by teammates. (`mobilenetv2_100.ra_in1k` until 2026-11-12) |
| TENT | SGD, momentum 0.9, lr 0.00025 at batch 64 (scaled linearly with batch size), 1 step per batch, reset before each corruption |
| Head fix | **Until 2026-11-13: on** for every Norm/TENT run (LeViT's `head.bn`, `head_dist.bn` kept on training statistics, not trained). **From 2026-11-13: off** (TENT as published), on only at batch 1. See the E10 entry |
| Hardware | the university GPU VM, NVIDIA RTX 3060 Ti (8 GB), PyTorch 2.14.1+cu130 |
| Repeats | one seed. Differences under about 0.5 points are within noise |

---

## Change of plan (2026-11-12, group decision)

- **TENT is studied as published, with no modifications.** The group decided not to modify TENT because
  of the issues that could arise. Blended statistics (Modification 1), update every k (Modification 2)
  and Modified TENT are dropped, and so are experiments E5A–E5C. Their code was removed from the
  `ashwin-LeVIT` branch.
- **New research question:** how does TENT behave on newer architectures it was not evaluated on, and
  what causes the differences from its behaviour on ResNet-50? This branch covers LeViT-256; the other
  models (ResNet-50 baseline, ConvNeXt-Tiny, ViT-B/16) are run by teammates.
- **Data stays the ImageNet-C weather subset only** (snow, frost, fog, brightness).
- **Experiments for LeViT in this branch:** E1–E4, E6, E7, plus E8 (learning rate), E9 (gradient size per
  update), E10 (head-fix ablation); optional E12 (severity sweep), E13 (seed repeats), A (which layers
  matter). `scripts/plan.py` prints them all.
- **The head fix stays**, described as model setup: without it TENT cannot run on LeViT at batch 1
  (PyTorch raises an error) and gives ±1 head features at batch 2. E10 shows what happens without it.
  *(Changed on 2026-11-13: see "Head fix off by default" below.)*
- **The blended-statistics runs below are exploratory.** They're kept for the record but aren't part of
  the plan and shouldn't appear in the report's results (at most one sentence in the discussion, flagged
  as exploratory).
- **MobileNetV2 is dropped.** Its E1 and E2 results below are kept for the record.

---

## E1: correctness check (2026-11-11, Ashwin)

Batch 64, 2,048 images per corruption. Command: `python scripts/plan.py --model <model> --only E1 | bash`.

### LeViT-256

| Run | snow | frost | fog | brightness | mean | collapse (snow/frost/fog/bright) | ms/batch | peak MB |
|---|---|---|---|---|---|---|---|---|
| `levit_e1_source` | 60.7% | 59.6% | 51.7% | 30.0% | 50.5% | 0.075 / 0.061 / 0.047 / 0.005 | 35–39 | 318 |
| `levit_e1_norm` | 57.4% | 54.3% | 46.0% | 28.5% | 46.6% | 0.006 / 0.011 / 0.004 / 0.004 | 39–42 | 393 |
| `levit_e1_tent` | 57.2% | 54.2% | **94.5%** | 28.3% | 58.5% | 0.006 / 0.011 / 0.022 / 0.003 | 90–92 | 2028 |

**Measured**
- Norm beats no adaptation on all four corruptions.
- TENT beats no adaptation on snow, frost and brightness. It **fails on fog**: 94.5% error, against 51.7% with no adaptation.
- In 256-image chunks, TENT's fog accuracy goes 0.44, then 0.00 for every chunk after. Norm stays at 0.51–0.63 throughout.
- The model resets before each corruption. Brightness comes right after fog and is fine, so the fog failure doesn't carry over.

**Status:** passes for Norm. Fails for TENT on fog. Investigated below.

### MobileNetV2

| Run | snow | frost | fog | brightness | mean | ms/batch | peak MB |
|---|---|---|---|---|---|---|---|
| `mobilenetv2_e1_source` | 85.2% | 82.2% | 82.6% | 42.7% | 73.2% | 35–36 | 794 |
| `mobilenetv2_e1_norm` | 76.5% | 72.4% | 61.4% | 42.2% | 63.1% | 40–41 | 808 |
| `mobilenetv2_e1_tent` | 76.6% | 72.3% | 60.8% | 42.2% | 63.0% | 112–113 | 4869–4873 |

No-adaptation collapse rates: snow 0.172, frost 0.040, fog 0.113, brightness 0.005. Norm and TENT are at 0.004–0.005.

**Measured**
- Norm and TENT both beat no adaptation on snow, frost and fog. Brightness barely changes, as expected.
- TENT is within 0.6 points of Norm on every corruption. It costs about 2.8× the time and 6× the peak memory.

**Status:** passes.

**Still open for E1**
- The manual comparison against the official TENT code on a few batches hasn't been done yet.
- "Blend with alpha = 0 reproduces TENT exactly" is covered by a unit test.

---

## Debugging: TENT's fog collapse on LeViT (2026-11-11, Ashwin)

All runs are LeViT, fog only, batch 64, the 2,048-image check slice, TENT unless stated otherwise.
Run folders: `outputs/levit_dbg_fog_*`.

Each command looked like this:
```
python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml --name levit_dbg_fog_<x> \
  --set adapt.method=tent --set data.num_examples=2048 --set "data.corruptions=[fog]" <changes>
```

### Results

Accuracy is per 256-image chunk, in stream order. Entropy is the mean prediction entropy in the first and last chunk; the maximum, a uniform prediction, is ln 1000 ≈ 6.9.

| Run | Change | Fog error | Accuracy per chunk | Entropy first → last | ms/batch | peak MB |
|---|---|---|---|---|---|---|
| `levit_e1_norm` | Norm (reference) | 46.0% | 0.54 0.52 0.63 0.51 0.53 0.52 0.54 0.53 | 4.1 → 4.1 | 39 | 393 |
| `levit_dbg_fog_lr0` | lr = 1e-12 (no effective update) | 46.0% | identical to Norm | 4.1 → 4.1 | 93 | 2028 |
| `levit_dbg_fog_lr0.00001` | lr 1e-5 | 48.1% | 0.53 0.55 0.59 0.50 0.51 0.49 0.52 0.47 | 4.1 → 4.9 | 95 | 2028 |
| `levit_dbg_fog_lr0.000025` | lr 2.5e-5 | 49.2% | 0.56 0.53 0.56 0.45 0.52 0.46 0.49 0.50 | 4.1 → 4.0 | 89 | 2028 |
| `levit_dbg_fog_lr0.00005` | lr 5e-5 | ≈58.6% (from the chunk means) | 0.55 0.53 0.57 0.46 0.34 0.34 0.31 0.21 | 3.9 → 5.9 | – | – |
| `levit_dbg_fog_lr0.0001` | lr 1e-4 | ran, but the numbers were never looked at | – | – | – | – |
| `levit_e1_tent` | default lr 2.5e-4 | 94.5% | 0.44 0.00 0.00 0.00 0.00 0.00 0.00 0.00 | 4.6 → 5.8 | 91 | 2028 |
| `levit_dbg_fog_noattnbn` | default lr; the 16 attention q/k/v BatchNorms not trained (`experiment.frozen_prefixes`) | 89.9% | 0.52 0.21 0.05 0.00 0.00 0.00 0.00 0.01 | 4.0 → 6.2 | 92 | 2028 |
| `levit_dbg_fog_blend0.5` | default lr; `experiment.bn_stats=blend`, alpha 0.5 | **38.4%** | 0.62 0.64 0.67 0.59 0.57 0.62 0.59 0.63 | 2.6 → 2.6 | 172 | 3342 |
| `levit_dbg_fog_normblend0.5` | **Norm** + blend alpha 0.5 (no gradient step) | **38.5%** | 0.62 0.64 0.67 0.59 0.57 0.61 0.59 0.63 | 2.6 → 2.7 | 53 | 588 |

The 16 attention layers frozen in `noattnbn` are `attn.qkv` in all 12 blocks, plus `attn_downsample.kv` and `attn_downsample.q.ln` in the two downsampling blocks.

### Blend on all four corruptions (exploratory; not part of the plan since 2026-11-12)

Batch 64, 2,048 images per corruption. The run folders keep the `levit_dbg_fog_` prefix but cover all four corruptions.

| Run | snow | frost | fog | brightness | mean | ms/batch | peak MB |
|---|---|---|---|---|---|---|---|
| Norm (`levit_e1_norm`) | 57.4% | 54.3% | 46.0% | 28.5% | 46.6% | 39–42 | 393 |
| Norm + blend 0.5 (`..._normblend0.5-all`) | 52.5% | 47.1% | 38.5% | 25.7% | 40.9% | 54 | 588 |
| TENT + blend 0.5 (`..._blend0.5-all`) | 52.5% | 47.0% | 38.4% | 25.7% | 40.9% | 169–175 | 3342 |
| Norm + blend 0.8 (`..._normblend0.8-all`) | 50.8% | 45.5% | 37.3% | 26.7% | 40.0% | 53–57 | 588 |
| TENT + blend 0.8 (`..._blend0.8-all`) | 50.6% | 45.3% | 37.0% | 26.6% | 39.9% | 164–179 | 3342 |

### Measured
1. **It isn't a code bug.** TENT with no effective update reproduces Norm exactly, chunk for chunk, so TENT's forward pass, the head fix and the statistics handling are correct. The collapse comes from the gradient updates.
2. **No learning rate makes plain TENT better than Norm on fog.** Learning rates up to 2.5e-5 are stable but end up 2–3 points *worse* than Norm. 5e-5 degrades over the stream, and 2.5e-4 collapses within about 8 updates.
3. **As TENT degrades, the entropy of incoming batches goes *up***, toward the uniform limit, even though TENT minimizes entropy on each batch.
4. **Freezing the attention BatchNorms does not prevent the collapse**: 89.9% error. It only delays it by about one chunk.
5. **Blending the statistics fixes it**, and **TENT's update adds nothing on top.** Norm + blend matches TENT + blend within 0.3 points on every corruption, at both alphas.
6. **Alpha 0.8 beats 0.5 on average** (40.0% vs 40.9%), but not on brightness (26.7% vs 25.7%).
7. **Cost:**

   | Method | ms/batch | Peak memory |
   |---|---|---|
   | Norm + blend | 53–57 | 588 MB |
   | TENT | about 91 | 2.0 GB |
   | TENT + blend | 164–179 | 3.3 GB |

   Blending itself makes TENT slower and heavier, because the blended BatchNorm is written out by hand in PyTorch instead of using the fused cuDNN kernel. That's an implementation cost, not something blending inherently requires.

### Interpretation
- The collapse looks like updates that fit the batch they were computed on and make the model worse for every later batch. The model ends up **uncertain** and wrong, not confidently wrong.
- The cause is spread across the network, not confined to the attention BatchNorms. That rules out the hypothesis that adapting q/k scales was blowing up the attention logits.
- On LeViT, the useful part of test-time adaptation is **where BatchNorm gets its statistics**, not the entropy gradient. For an edge device, that suggests dropping the backward pass and blending the statistics: at 2,048 images and batch 64, that's about 6 points better than Norm for roughly a third of TENT + blend's time and a sixth of its memory.

### Still open
- These are 2,048-image, batch-64 runs. Confirm them on the full 10,000 images, and in E5A at batch 1, 4, 16 and 64 (`--small-batches 1,4,16,64`).
- Read the lr 1e-4 run's numbers, or rerun the learning-rate sweep on 10,000 images if it goes in the report.
- Decide whether the learning-rate and attention-freeze checks go in E6 as a diagnostic paragraph (state the 2,048-image fog slice) or get rerun at full size. The attention check fits Option B's "which layers to adapt" test.
- Delete or move the `outputs/levit_dbg_*` folders before the final `summarize.py`, so they don't mix with the real runs.

---

## E2: main comparison at batch 64 (2026-11-11, Ashwin)

Batch 64, 10,000 images per corruption. Command: `python scripts/plan.py --model <model> --only E2 | bash`.
Modified TENT isn't included yet: it's added after E5C.

### LeViT-256

| Run | snow | frost | fog | brightness | mean | collapse (snow/frost/fog/bright) | ms/batch | peak MB |
|---|---|---|---|---|---|---|---|---|
| `levit_e2_source` | 59.5% | 59.8% | 51.7% | 28.5% | 49.9% | 0.069 / 0.051 / 0.051 / 0.004 | 37–38 | 318 |
| `levit_e2_norm` | 56.1% | 53.3% | 45.1% | 27.6% | 45.5% | 0.006 / 0.008 / 0.004 / 0.003 | 39–40 | 393 |
| `levit_e2_tent` | 55.4% | 53.3% | **98.7%** | 27.5% | 58.7% | 0.006 / 0.008 / 0.020 / 0.003 | 91–95 | 2028 |

### MobileNetV2

| Run | snow | frost | fog | brightness | mean | collapse (snow/frost/fog/bright) | ms/batch | peak MB |
|---|---|---|---|---|---|---|---|---|
| `mobilenetv2_e2_source` | 84.5% | 83.2% | 82.2% | 42.9% | 73.2% | 0.168 / 0.044 / 0.122 / 0.004 | 36 | 794 |
| `mobilenetv2_e2_norm` | 75.8% | 72.5% | 60.2% | 42.3% | 62.7% | 0.004 / 0.005 / 0.003 / 0.002 | 40–41 | 808 |
| `mobilenetv2_e2_tent` | 75.4% | 72.3% | 59.3% | 42.1% | 62.3% | 0.004 / 0.004 / 0.003 / 0.002 | 113–118 | 4869–4873 |

### Measured
- **LeViT:** the fog collapse reproduces on the full subset, at 98.7% error. On the other three corruptions, TENT is within 0.7 points of Norm: 0.7 better on snow, equal on frost, 0.1 better on brightness. The longer stream (about 156 updates instead of 32) doesn't let TENT pull ahead.
- **MobileNetV2:** TENT is stable, and better than Norm by 0.4 points on average (0.9 on fog). It costs about 2.8× the time per batch and 6× the peak memory.
- **On both models, Norm alone accounts for almost all of the gain over no adaptation:**

  | Model | Norm vs no adaptation | TENT vs Norm |
  |---|---|---|
  | LeViT | −4.4 points | collapses on fog, otherwise within 0.7 |
  | MobileNetV2 | −10.5 points | −0.4 points |

- **No adaptation collapses noticeably on MobileNetV2:** on snow, 16.8% of all predictions go to one class. Any form of test-batch statistics removes it.

### Interpretation
At batch 64, on both edge models, TENT's benefit comes almost entirely from test-batch BatchNorm statistics. The entropy gradient adds little on the CNN and is unstable on LeViT, while it multiplies the time and memory cost. E3 will show whether that changes at small batches, where batch statistics get noisy.

---

## LeViT-256: first full results, head fix on (2026-11-13, Ashwin)

**Superseded:** these runs used the head fix for every Norm and TENT run, so they are *not* TENT as
published. Kept as the "head fix on" record; the main numbers are in the rerun section below. ImageNet-C weather, severity 5, seed 0, 10,000 images per corruption (E1 and E7: 2,048).
Full tables: `docs/results/levit_summary_2026-11-13.md` (a copy of `outputs/summary.md`). Figures are in
`outputs/figures/` on the VM. Numbers below are **accuracy** (higher is better) unless stated.

### Reproducibility
The E1 and E2 reruns match the 2026-11-11 runs exactly (for example, TENT fog error 94.5% in E1 and 98.7% in
E2 both times). Same machine, same seed: results are reproducible.

### E2: main comparison, batch 64

| Method | snow | frost | fog | brightness | mean | collapse | mean confidence | entropy |
|---|---|---|---|---|---|---|---|---|
| No adaptation | 40.5% | 40.2% | 48.3% | 71.5% | 50.1% | 4.4% | 61.3% | 1.94 |
| Norm | 43.9% | 46.7% | 54.9% | 72.4% | 54.5% | 0.5% | 42.3% | 3.43 |
| TENT | 44.6% | 46.7% | **1.3%** | 72.5% | 41.3% | 0.9% | 38.5% | 3.62 |

Macro F1 tracks accuracy (TENT fog F1 1.4%). Model size: 18.9M parameters, 71,104 adapted by TENT (0.38%),
64 BatchNorm layers (60 BatchNorm1d, 4 BatchNorm2d).

**Measured**
- Norm improves every corruption (+4.3 points on average). TENT matches Norm on snow, frost and brightness
  (within 0.7 points) and collapses on fog (1.3%).
- Without adaptation LeViT is overconfident: 61% mean confidence at 50% accuracy. Norm and TENT lower
  confidence and raise entropy.

### E3: batch-size sweep (mean accuracy, collapse rate in brackets)

| Method | bs 1 | bs 2 | bs 4 | bs 16 | bs 64 |
|---|---|---|---|---|---|
| No adaptation | 50.1% | 50.1% | 50.1% | 50.1% | 50.1% |
| Norm | 0.1% (100%) | 12.0% (2.6%) | 32.8% (1.3%) | 50.8% (0.6%) | 54.5% (0.5%) |
| TENT | 0.1% (100%) | 12.1% (2.6%) | 32.9% (1.3%) | 50.6% (0.6%) | 41.3% (0.9%) |

**Measured**
- Below batch 16, Norm and TENT both do worse than no adaptation, and **TENT equals Norm** at every batch size
  up to 16. At batch 1 both predict a single class for every image (collapse rate 100%).
- Batch 16 is roughly break-even with no adaptation; only batch 64 gains (Norm).

**Interpretation:** the small-batch failure comes from the batch statistics, not from TENT's update. At batch
1, every BatchNorm layer normalizes an image by its own statistics, which appears to remove the information
the classifier needs.

### E4: cost (median-based, RTX 3060 Ti)

| Method | batch | ms per batch | images/s | peak MB | activation MB |
|---|---|---|---|---|---|
| No adaptation | 1 | 16.1 | 62 | 203 | 5 |
| Norm | 1 | 16.8 | 59 | 277 | 5 |
| TENT | 1 | 50.4 (fwd 22.5, bwd 25.8, step 1.1) | 20 | 309 | 29 |
| No adaptation | 64 | 34.7 | 1,845 | 2,564 | 196 |
| Norm | 64 | 37.3 | 1,717 | 2,640 | 197 |
| TENT | 64 | 94.3 (fwd 36.9, bwd 54.9, step 1.1) | 679 | 4,275 | 1,825 |

TENT costs about 2.7–3.1× the time per batch of plain inference, and about 9× the activation memory at
batch 64. Most of the extra time is the backward pass. Norm costs almost nothing extra.

### E6: over the batch-64 stream (first → last 500-image window)
- TENT on **fog**: 22.6% → 0.0% accuracy, entropy 5.26 → 5.55 (rising toward the uniform 6.91).
- TENT on **snow**: 43.0% → 48.2%, entropy 4.29 → 3.47; on **frost**: 43.6% → 46.8%. TENT's update does
  help over time on these, ending about 1–3 points above Norm's last window.
- At batch 1 the collapse rate is 100% in every window, for every corruption.

### E7: BatchNorm statistics by stage (2,048 images)
- **Fog's variance shift is concentrated in the earliest layers:** stem 1.76 (snow 0.54, frost 0.56,
  brightness 0.45); stage 0: 0.59 (others 0.22–0.42). From stage 1 on, fog looks like the other corruptions.
- Mean shift is similar across corruptions (about 0.13–0.34).
- Batch noise roughly halves each time the batch size quadruples, and grows with depth; the pooled head
  layers are the noisiest (0.70–0.73 at batch 1).

### E8: learning-rate sensitivity (TENT, batch 64)

| lr | snow | frost | fog | brightness | mean |
|---|---|---|---|---|---|
| 0.00001 | 43.4% | 46.7% | 48.6% | 72.4% | 52.8% |
| 0.000025 | 44.1% | 46.7% | 42.0% | 72.4% | 51.3% |
| 0.0001 | 44.2% | 46.6% | 19.0% | 72.5% | 45.6% |
| 0.00025 (default) | 44.6% | 46.7% | 1.3% | 72.5% | 41.3% |
| 0.001 | 46.3% | 47.7% | 1.8% | 72.4% | 42.0% |
| Norm (reference) | 43.9% | 46.7% | 54.9% | 72.4% | 54.5% |

**Measured**
- On fog, accuracy falls steadily as the learning rate rises. **Even at 0.00001, TENT is 6 points below Norm on
  fog.** No learning rate tested beats Norm on fog or on average.
- On snow and frost, larger learning rates help slightly (lr 0.001: +2.4 and +1.0 over Norm).

### E9: size of TENT's updates (batch 64)

| | snow | frost | fog | brightness |
|---|---|---|---|---|
| gradient norm, first update | 3.7 | 4.0 | **17,800** | 1.8 |
| gradient norm, mean | 8.2 | 4.3 | **3,740** | 2.5 |
| gradient norm, max | 158 | 25 | **430,000** | 35 |
| parameter change per update, mean | 0.0086 | 0.0043 | **8.15** | 0.0027 |

**Measured:** on fog, TENT's gradients are hundreds to thousands of times larger than on the other
corruptions (first update: about 4,000–10,000×; mean: about 450–1,500×), and this is **already the case at the
first update**, before any adaptation has happened. Each update moves the parameters about 1,000–3,000×
further.

**Interpretation:** this supports the explanation of the fog collapse: fog changes the early layers'
statistics far more than the other corruptions (E7), and the gradients through those BatchNorm layers are huge
from the first batch, so each step overshoots. Still to check: whether fog *shrinks* the variance (the
hypothesis) or changes it in the other direction; E7 reports the size of the shift, not its sign.

### E10: head-fix ablation (TENT, mean accuracy)

| batch | with head fix (E3) | without | collapse without |
|---|---|---|---|
| 2 | 12.1% | 9.9% | 1.5% |
| 4 | 32.9% | 32.7% | 1.1% |
| 64 | 41.3% | **47.7%** | 0.5% |

**Measured**
- Batch 1 without the fix can't run (PyTorch error); at batch 2 the fix helps a little; at batch 4 it makes no
  difference.
- **Unexpected:** at batch 64, TENT is 6.4 points *better* without the head fix, and all of the difference is
  fog: **26.7% without the fix against 1.3% with it** (error 73.3% vs 98.7%). The other three corruptions are
  unchanged.
- So the head fix makes the fog collapse much worse at batch 64, but isn't its cause: without it, TENT on fog
  is still far below Norm (54.9%) and no adaptation (48.3%).

**Interpretation (hypothesis):** without the fix, the two head BatchNorms re-normalize the pooled features with
each batch's own statistics, which partly cancels the large feature changes caused by TENT's oversized fog
updates before they reach the classifier. With the fix, those layers use fixed training statistics, so the
changes pass straight through.

**Consequence for the report:** TENT as published has no head fix, and at batch 64 it runs without one. The
"TENT as published" numbers at batch 4 and above should therefore come from runs *without* the head fix, with
the head fix used only where TENT can't otherwise run (batch 1) or breaks (batch 2). Norm needs the same
treatment. To run: Norm and TENT without the head fix at batch 4, 16, 64.

### Open after this round
- Norm and TENT without the head fix at batch 4, 16 and 64, so the main tables use TENT as published.
- E7: sign of fog's variance shift in the stem (smaller or larger than training?).
- ResNet-50 baseline (teammate): needed to show the fog collapse is specific to LeViT.
- E13 (seeds), E12 (severity) still optional.

---

## Head fix off by default (2026-11-13, group decision)

E10 showed the head fix changes TENT's results at batch 64 (TENT on fog: 1.3% with it, 26.7% without), so it is
not just setup. From now on:
- **Every run is TENT as published (head fix off)**, except LeViT at batch 1, where TENT can't run without it
  (PyTorch raises an error). `scripts/plan.py` turns it on for those runs only and labels them.
- **E10 now runs Norm and TENT with the head fix ON** at batch 2, 4, 16 and 64, compared with E3.
- **The LeViT results in the section above used the head fix for every Norm and TENT run.** They become the
  "head fix on" data. The main LeViT numbers (E1–E4 Norm/TENT, E8, E9) need rerunning without it. No-adaptation
  runs, E7 and the batch-1 runs are unaffected.

## LeViT-256: TENT as published, rerun (2026-11-13, Ashwin)

The main LeViT results. Every Norm and TENT run is TENT as published (head fix off), except the batch-1 runs
(E3, E4), where TENT can't run on LeViT without it. Checked on the VM: `freeze_pooled_bn: true` appears only in
the 4 batch-1 runs and the 8 E10 runs. 37 runs, no errors in either log. ImageNet-C weather, severity 5,
seed 0, 10,000 images per corruption (E1 and E7: 2,048). Numbers are **accuracy** unless stated. Old
head-fix-on runs are in `outputs_old/` and `outputs_headfix/` on the VM.

### E1: correctness check (batch 64, 2,048 images)

| Method | snow | frost | fog | brightness | check |
|---|---|---|---|---|---|
| Norm | 39.3% → 42.7% | 40.4% → 45.9% | 48.3% → 53.9% | 70.0% → 71.6% | pass |
| TENT | 39.3% → 42.8% | 40.4% → 45.8% | 48.3% → **37.9%** | 70.0% → 71.6% | CHECK (fog) |

The fog CHECK is the fog failure below, already visible in the first 2,048 images, not a pipeline bug: Norm
passes everywhere, and TENT matches Norm on the other three.

### E2: main comparison, batch 64

| Method | snow | frost | fog | brightness | mean | vs no adapt. | vs Norm | collapse | confidence | entropy |
|---|---|---|---|---|---|---|---|---|---|---|
| No adaptation | 40.5% | 40.2% | 48.3% | 71.5% | 50.1% | | | 4.4% | 61.3% | 1.94 |
| Norm | 44.0% | 46.7% | 54.8% | 72.4% | 54.5% | +4.4 | | 0.5% | 52.5% | 2.60 |
| TENT | 44.8% | 46.9% | **26.7%** | 72.4% | 47.7% | −2.4 | −6.8 | 0.5% | 48.0% | 2.86 |

Macro precision / recall / F1 (%): no adaptation snow 56.6/40.4/42.2, frost 57.9/40.0/42.4, fog 62.1/48.0/49.8,
brightness 74.2/71.5/70.6. Norm 47.0/44.0/43.0, 50.9/46.7/46.3, 57.1/54.6/53.2, 73.2/72.5/71.4. TENT
47.6/44.8/43.8, 50.8/46.8/46.4, 30.9/26.6/25.7, 73.2/72.5/71.4. Model size: 18.9M parameters, 73,152 adapted by
TENT (0.39%), 60 BatchNorm1d + 4 BatchNorm2d.

**Measured**
- Norm improves every corruption (+4.4 points on average). TENT adds almost nothing on top of Norm where it
  works (snow +0.8, frost +0.2, brightness 0.0) and loses 28 points against Norm on fog (26.7% vs 54.8%), which
  makes TENT worse than no adaptation on average (−2.4).
- TENT's fog failure is **not class collapse**: collapse stays at 0.5–1%. Predictions stay spread across
  classes and are simply wrong. Over the stream, TENT's fog entropy *rises* from 2.81 to 4.12 (E6), although
  TENT minimizes entropy: the updates overshoot instead of converging.
- No adaptation has the highest macro precision despite the lowest accuracy (e.g. snow 56.6% vs Norm 47.0%):
  it is overconfident (61% confidence at 50% accuracy) and its predictions concentrate (4.4% collapse), so the
  classes it does predict are predicted conservatively. F1 is the fairer single number.

**Interpretation / wording for the report:** call it the "fog failure" or "divergence on fog", not "fog
collapse". The old head-fix-on runs gave 1.3% on fog; as published, TENT keeps 26.7%.

### E3: batch-size sweep (mean accuracy, collapse rate in brackets)

| Method | bs 1 (head fix) | bs 2 | bs 4 | bs 16 | bs 64 |
|---|---|---|---|---|---|
| No adaptation | 50.1% | 50.1% | 50.1% | 50.1% | 50.1% |
| Norm | 0.1% (100%) | 9.6% (1.4%) | 32.3% (1.1%) | 50.8% (0.5%) | 54.5% (0.5%) |
| TENT | 0.1% (100%) | 9.9% (1.5%) | 32.7% (1.1%) | 51.1% (0.5%) | 47.7% (0.5%) |

**Measured**
- Below batch 64, Norm and TENT are within 0.4 points of each other at every batch size, so the small-batch
  failure comes from the batch statistics, not from TENT's update.
- Batch 1: every prediction goes to one class (100% collapse) for both Norm and TENT. Batch 16 is the smallest
  size that beats no adaptation, and only barely.
- TENT's fog failure appears only at batch 64: at batch 16, TENT on fog reaches 51.3% (E10 table), close to
  Norm.

**Interpretation (hypothesis):** at batch 1, LeViT's BatchNorm1d layers normalize over the tokens of a single
image, which removes per-image information much like instance normalization, so every image ends up looking
alike to the classifier.

### E4: cost (RTX 3060 Ti)

| Method | batch | plain ms | total ms | p95 ms | fwd / bwd / step ms | images/s plain / adapt | peak MB plain / adapt |
|---|---|---|---|---|---|---|---|
| No adaptation | 1 | 15.88 | 15.81 | 19.40 | | 63 / 63 | 200 / 203 |
| Norm | 1 | 19.14 | 17.35 | 20.13 | | 52 / 58 | 274 / 277 |
| TENT | 1 | 18.79 | 56.22 | 69.92 | 22.58 / 30.74 / 1.31 | 53 / 18 | 273 / 309 |
| No adaptation | 64 | 35.24 | 35.47 | 35.69 | | 1816 / 1804 | 2561 / 2564 |
| Norm | 64 | 35.29 | 37.98 | 38.27 | | 1814 / 1685 | 2636 / 2639 |
| TENT | 64 | 35.22 | 97.54 | 105.56 | 37.42 / 57.48 / 1.29 | 1817 / 656 | 2635 / 4273 |

**Measured**
- Norm is nearly free: +7% time per batch at batch 64.
- TENT costs 2.8× the time per batch at batch 64 (97.5 vs 35.2 ms) and about 3 to 3.6× at batch 1 (timings at
  batch 1 are noisy: 56.2 ms against 18.8 ms in the same run, or 15.8 ms for the separate no-adaptation run), and cuts throughput
  from about 1,800 to 656 images/s. The backward pass is the largest part (57.5 of 97.5 ms).
- TENT needs about 1.6 GB more memory than plain inference at batch 64: activation memory is 1,822 MB vs
  196 MB, the extra being activations kept for the backward pass. **Do not quote the peak-MB ratio (2.6 → 4.3 GB,
  1.6×).** The profiler keeps its 60 preloaded input batches on the GPU (about 2.2 GB at batch 64), and that is
  inside every peak figure, so the ratio is inflated. Quote the activation figures or the difference.
- The prediction itself is available after the forward pass (37.4 ms at batch 64); the rest is the update.

### E6: over the batch-64 stream (first → last 500-image window)

| Method | corruption | accuracy | entropy |
|---|---|---|---|
| Norm | fog | 52.2% → 54.4% | 2.79 → 2.56 |
| TENT | snow | 42.2% → 47.0% | 3.24 → 3.01 |
| TENT | frost | 43.6% → 46.0% | 3.35 → 2.94 |
| TENT | fog | 50.6% → **22.6%** | 2.81 → **4.12** |
| TENT | brightness | 71.8% → 71.6% | 1.31 → 1.25 |

TENT starts on fog at Norm's level (50.6%) and degrades over the stream; on snow and frost it improves and its
entropy falls, as intended. At batch 1, collapse is 100% from the first window to the last, on all four
corruptions. Full table in the summary.

### E7: BatchNorm statistics, and the direction of the shift (2,048 images)

Variance shift by stage (training standard deviations): fog's stem is 1.76 against 0.45–0.56 for the others;
stages.0 0.59 vs 0.22–0.42; later stages similar across corruptions. `analysis/variance_sign.py` gives the
direction, mean log(var_test / var_train) over the first 12 BatchNorm layers:

| Layer | snow | frost | fog | brightness |
|---|---|---|---|---|
| stem.conv1.bn | −0.72 | −0.85 | **−2.93** | −0.48 |
| stem.conv2.bn | −0.30 | −0.40 | −1.87 | −0.35 |
| stem.conv3.bn | −0.14 | −0.37 | −1.28 | −0.06 |
| stem.conv4.bn | −0.10 | −0.46 | −0.96 | −0.07 |
| stages.0 (8 layers) | −0.14 to −0.32 | −0.31 to −0.84 | −0.42 to −1.45 | −0.08 to −0.30 |

**Measured**
- Every value is negative: all four corruptions *shrink* the feature variance compared with training.
- Fog shrinks it far more: in the first layer the variance is e^−2.93 ≈ 1/19 of training (about 4.3× smaller
  standard deviation), against 1/2.3 to 1/1.6 for the others. The gap narrows with depth.
- Noise (one batch's statistics vs the whole split) halves each time the batch size quadruples, as expected,
  and is largest in the two head layers (0.70–0.73 at batch 1).

**Interpretation:** fog lowers image contrast, so early features vary much less than in training, and fog moves
early-layer statistics more than any other corruption. But ResNet-50 shows the same large fog shift (E7 in the
ResNet-50 section) and TENT works there, so this shift alone does not explain LeViT's failure.

### E8: learning-rate sensitivity (TENT, batch 64)

| lr | snow | frost | fog | brightness | mean | vs Norm |
|---|---|---|---|---|---|---|
| 0.00001 | 44.2% | 46.8% | 30.9% | 72.4% | 48.6% | −5.9 |
| 0.000025 | 43.7% | 46.8% | 36.5% | 72.4% | 49.8% | −4.7 |
| 0.0001 | 44.2% | 46.8% | 29.7% | 72.4% | 48.3% | −6.2 |
| 0.00025 (published) | 44.8% | 46.9% | 26.7% | 72.4% | 47.7% | −6.8 |
| 0.001 | 46.1% | 47.9% | 4.0% | 72.5% | 42.6% | −11.9 |

**Measured**
- No learning rate makes TENT beat Norm on average at batch 64. Even at 1/25 of the published rate, fog is
  30.9%, below no adaptation (48.3%). (Lower rates were run in the follow-up round below: fog recovers at 1e-6.)
- There is a trade-off: a larger learning rate helps snow and frost (best at 0.001) and destroys fog (4.0%).
- Fog is not monotonic in the learning rate (36.5% at 0.000025, 30.9% at 0.00001): with one seed, treat
  differences of a few points on fog as noisy.

### E9: size of TENT's updates (batch 64)

| Corruption | first gradient | mean gradient | max gradient | mean update | accuracy |
|---|---|---|---|---|---|
| snow | 2.3 | 4.91 | 340 | 0.0074 | 44.8% |
| frost | 2.26 | 2.07 | 3.63 | 0.0023 | 46.9% |
| fog | **12,800** | 251 | 12,800 | 0.322 | 26.7% |
| brightness | 1.12 | 1.28 | 7.29 | 0.0015 | 72.4% |

**Measured**
- On fog the very first gradient is about 12,800, roughly 5,000–11,000× the others, and it is the largest of
  the stream. The mean update is 40–210× larger than on the other corruptions.
- Snow has one spike (340) but recovers.

**Interpretation (revised 2026-11-13 after the ResNet-50 baseline; see that section):** E7 and E9 show *where* the
failure appears, but not yet *why*. The first explanation we wrote (fog shrinks early-layer variance, BatchNorm
divides by it, the gradient is amplified) is **not enough on its own**: ResNet-50 sees an equally large fog
shift in its first layers (variance shift 1.95 in `bn1`, against 1.76 for LeViT's stem) and its first fog
gradient is a normal 6.0. What is established: on LeViT the first fog update is a gradient of about 12,800,
momentum carries it forward, the model never recovers (E6: entropy rises). The follow-ups below show that this is a
**step-size problem** (fog is fine at lr 1e-6 or lower) and that the damage comes from adapting the early and middle
layers; the largest first-batch gradient is in one first-stage attention layer, but that layer is not the cause.
(An earlier version of this paragraph said a lower learning rate would not help. E8 had not gone low enough; it was wrong.)

### E10: head-fix extension (accuracy; "as published" = E3)

| Method | batch | as published | head fix on | fog, as published | fog, head fix on |
|---|---|---|---|---|---|
| Norm | 2 | 9.6% | 12.0% | 8.8% | 11.1% |
| Norm | 4 | 32.3% | 32.8% | 32.5% | 32.8% |
| Norm | 16 | 50.8% | 50.8% | 51.5% | 51.7% |
| Norm | 64 | 54.5% | 54.5% | 54.8% | 54.9% |
| TENT | 2 | 9.9% | 12.1% | 9.5% | 11.2% |
| TENT | 4 | 32.7% | 32.9% | 33.0% | 33.1% |
| TENT | 16 | 51.1% | 50.6% | 51.3% | 49.9% |
| TENT | 64 | 47.7% | **41.3%** | 26.7% | **1.3%** |

**Measured**
- At batch 2 the head fix helps slightly (+2.2 to +2.4 points), consistent with the head features becoming ±1
  without it. At batch 4–16 it makes no meaningful difference (≤ 1.4 points).
- At batch 64 it only matters for TENT on fog, where it turns 26.7% into 1.3%. Norm is unaffected at every
  batch size above 2.

**Interpretation:** treating LeViT's BatchNorm-after-pooling layers differently matters little by itself; it
matters when combined with TENT's unstable fog updates. Adapting the head layers seems to absorb part of the
fog shift, and freezing them pushes all of it into the earlier layers.

### Open after this round
- **Why the fog failure appears at batch 64 but not at 16** (51.3% at 16, 26.7% at 64). The learning rate
  alone doesn't explain it (E8: 1/25 of the rate at batch 64 still fails). Cheap check: rerun E9's gradient
  logging at batch 16 on fog and compare the first gradient.
- ~~ResNet-50 baseline: does ResNet-50 show the same first-update spike on fog?~~ Answered 2026-11-13: no. Its
  first fog gradient is 6.0 and TENT improves fog from 24.6% to 53.4%. The failure is specific to LeViT.
- ~~Which LeViT layers produce the 12,800 gradient on the first fog batch.~~ Answered 2026-11-13: `stages.0.blocks.3.attn.qkv.bn.weight` (64% of the squared norm); see the follow-up above. Freeze test pending.
- Only one seed: E13 would show whether the few-point differences on fog in E8 are noise.
- Figures from `analysis/plots.py` and failure-case images from `analysis/qualitative.py` (include images TENT
  fixed, not only ones it broke).


### E9 follow-up: where the fog gradient comes from (2026-11-13, Ashwin)

`analysis/layer_gradients.py` runs TENT as in E2 and logs the gradient norm of every adapted parameter before each
update (first 5 batches, batch 64, fog and snow). Raw output: `docs/results/layer_gradients_2026-11-13.txt`. Check:
the first fog batch's total is 12,774.7, matching E9's 1.28e4.

**Measured (LeViT-256)**
- **One parameter carries most of the first fog gradient:** `stages.0.blocks.3.attn.qkv.bn.weight` has norm 10,251,
  which is 64.4% of the squared total. The first stage (`stages.0`) holds 93.2% of it; the stem holds about 6.6%
  (conv1 2.7%, conv4 2.0%, conv3 1.7%, conv2 0.2%); stages 1 and 2 hold about 0.1%. All of the top 12 are BatchNorm
  scales (`.weight`) in the first stage or the stem.
- **Snow is spread out and small:** the first snow batch has total 2.3, with no layer above 7.3%. The fog value for
  that same `qkv` scale is over 10,000 against well under 1 for snow.
- **The spikes repeat:** fog total gradient norm per batch is 12,775, 51, 2,489, 67, 2,862 (entropy 3.13, 2.42, 2.50,
  2.82, 3.15). Entropy falls once, then rises again while the gradient keeps jumping into the thousands on
  alternate batches. Snow stays at 2 to 4 with entropy 2.9 to 3.6.

**Measured (ResNet-50, same script)**
- Fog first batch total 6.0, snow 5.8, later fog batches 6 to 8. The largest single parameter holds 3.1% of the
  squared total (`layer4.0.bn1.weight`, 1.07); the gradient is spread across `layer3` and `layer4`.

**Interpretation**
- The failure is not a spike in LeViT's stem or a general scale problem. It is concentrated in one layer's
  BatchNorm scale inside the first attention block group, and the E7 statistics shift does not predict it (LeViT's
  `stages.0` variance shift on fog is 0.59, modest next to the stem's 1.76; ResNet-50's `bn1` is 1.95 with no spike).
- The single-layer hypothesis (that this one `qkv` scale causes the failure) was tested and **is not supported**:
  freezing it leaves fog at 8.7%. See the follow-up round below for what the damage does depend on.

```
uv run --no-sync python -m tnt_pytorch.experiments run --config cfgs/levit_weather.yaml --name levit_fog_freeze_qkv3 --set adapt.method=tent --set 'experiment.frozen_prefixes=[stages.0.blocks.3.attn.qkv.bn]' --set 'data.corruptions=[fog]'
```

### Follow-up round: where and why TENT breaks fog on LeViT (2026-11-13, Ashwin)

Raw numbers: `docs/results/levit_followups_2026-11-13.md` and `docs/results/summary_4models_2026-11-13.md`. All runs
are TENT at batch 64 on 10,000 fog images unless stated, one seed. Norm on fog is 54.8%, TENT as published 26.7%.

#### Which layers adapt (fog only)

| Adapted layers | Fog accuracy | Entropy |
|---|---|---|
| All 73,152 parameters (as published) | 26.7% | |
| All except `stages.0.blocks.3.attn.qkv.bn` | 8.7% | 4.76 |
| All except `stages.0` | 19.3% | 4.50 |
| Only the stem | 15.1% | 5.02 |
| Only `stages.0` | 42.4% | 3.31 |
| Only `stages.1` | 24.7% | 5.19 |
| Only `stages.2` | 54.9% | 2.59 |
| Only `head`, `head_dist` | 54.9% | 2.59 |

**Measured:** adapting only the stem, stage 0 or stage 1 breaks fog (15.1%, 42.4%, 24.7%); adapting only stage 2 or the
heads leaves it at Norm's level (54.9%). Removing one part is not reliably better: freezing stage 0 (19.3%) or one
layer (8.7%) leaves fog failing, and the head fix in E10 makes it worse (1.3%).

**Interpretation:** no single layer or stage is the cause. The damage comes from updating the early and middle layers,
where a change propagates through most of the network; the late layers are harmless. The first-batch gradient (above)
shows where the gradient is largest, not where the damage happens. Single runs, one seed: differences of a few points
are not reliable, but the split between 15 to 42% and 55% is large.

#### Learning rate (E8 extension, all four corruptions)

| lr | snow | frost | fog | brightness | mean |
|---|---|---|---|---|---|
| Norm (no updates) | 44.0% | 46.7% | 54.8% | 72.4% | 54.5% |
| 1e-7 | 44.0% | 46.7% | 54.8% | 72.4% | 54.5% |
| 1e-6 | 44.1% | 46.7% | 55.2% | 72.3% | 54.6% |
| 3e-6 | 44.0% | 46.7% | 50.2% | 72.4% | 53.3% |
| 1e-5 | 44.2% | 46.8% | 30.9% | 72.4% | 48.6% |
| 2.5e-5 | 43.7% | 46.8% | 36.5% | 72.4% | 49.8% |
| 1e-4 | 44.2% | 46.8% | 29.7% | 72.4% | 48.3% |
| 2.5e-4 (published) | 44.8% | 46.9% | 26.7% | 72.4% | 47.7% |
| 1e-3 | 46.1% | 47.9% | 4.0% | 72.5% | 42.6% |

The three new rows are derived from the printed error (accuracy = 1 - error, about 0.05 rounding); the summary table
has exact values. Fog alone at 1e-7 and 1e-6: 54.8% and 55.2%.

**Measured:** at 1e-6 or lower fog is fine, at 3e-6 it starts to degrade (50.2%) and at 1e-5 and above it fails. At those
small rates TENT equals Norm on every corruption to within 0.1 point (fog +0.4 at 1e-6). Gains on snow and frost need
large rates (lr 1e-3: +2.1 and +1.2 over Norm) and those rates destroy fog. The best mean accuracy over all rates is
54.6% at 1e-6, against Norm's 54.5%.

**Interpretation:** the fog failure is a step-size instability: the published rate is about 250 times larger than the
largest stable one on LeViT, whose first fog gradient is about 12,800 (E9). No learning rate we tried makes TENT
better than Norm on LeViT: it is stable only where it barely changes the model. This corrects the earlier statement
that the failure is not a learning-rate problem (E8 had not gone below 1e-5). Fog is non-monotonic in the rate (36.5% at
2.5e-5 against 30.9% at 1e-5), so with one seed read the unstable rates as "fails", not as a ranking.

#### E2 at 50,000 images per corruption (`levitfull`, the paper's stream length)

| Method | snow | frost | fog | brightness | mean | vs no adapt. | vs Norm |
|---|---|---|---|---|---|---|---|
| No adaptation | 40.9% | 39.6% | 48.3% | 71.3% | 50.0% | | |
| Norm | 44.4% | 46.5% | 54.3% | 72.4% | 54.4% | +4.3 | |
| TENT | 43.4% | 48.5% | 24.4% | 72.7% | 47.2% | -2.8 | -7.2 |

Over the stream (first to last 500-image window): TENT fog 50.6% to 26.0% with entropy 2.81 to 3.40 (it raises the
entropy it minimizes); TENT snow 42.2% to 42.4% while entropy falls 3.24 to 2.24 (Norm snow reaches 48.2%); TENT frost
43.6% to 55.2% (Norm 50.6%); TENT brightness 71.8% to 76.8% (Norm 75.8%).

**Caution:** each window is 500 images, so one window's accuracy is uncertain by about 2 points and the difference of two
windows by about 3. Window numbers are reliable only for large gaps (fog, and ResNet-50's snow, frost and fog); for small
differences use the full-stream accuracies. Norm has no memory, so its first-to-last change shows image difficulty, not
adaptation: only the TENT-minus-Norm gap reflects adaptation. A 5,000-image binning would be more reliable.

**Measured:** a five times longer stream does not rescue LeViT: fog stays at 24.4% and the mean is 7.2 points below
Norm (6.8 at 10,000 images). Over the full stream TENT is +2.0 over Norm on frost, +0.3 on brightness (within noise), -1.0 on snow and -29.9 on fog. ResNet-50's gain
over Norm doubled with the longer stream (+4.2 to +8.2); LeViT's did not.

**Interpretation:** the 10,000-image numbers do not hide a TENT advantage on LeViT. On snow, TENT's entropy falls (3.24 to 2.24) while its
accuracy is not above Norm's (43.4% against 44.4% over the full stream), which is the risk of an entropy objective.

#### Still open
- Why LeViT's early-layer fog gradient is so large (about 12,800, against about 6 on ResNet-50). Where and how big are
  known; the mechanism is not. Candidates (untested): how BatchNorm sits inside LeViT's attention blocks, and fog's
  low contrast.
- Whether any learning rate or schedule gives TENT a real gain on LeViT; none of those tried does.

## ResNet-50 baseline (2026-11-13, Ashwin)

Weights `resnet50.tv_in1k` (the original torchvision ImageNet-1k model that TENT's paper used, not `tv2_in1k`).
TENT as published, no head fix anywhere (ResNet-50 has no BatchNorm after pooling, so TENT runs even at batch 1).
ImageNet-C weather, severity 5, seed 0, 10,000 images per corruption (E1 and E7: 2,048). 29 runs, no errors.
The E4 batch-64 profiles used 10 timed + 5 warm-up batches instead of 50 + 10, because the default ran out of
memory on the 8 GB card (see the engineering notes). Full tables: `docs/results/summary_resnet50_levit_2026-11-13.md`.
Numbers are **accuracy** unless stated.

### E1: correctness check (batch 64, 2,048 images)

| Method | snow | frost | fog | brightness | check |
|---|---|---|---|---|---|
| Norm | 16.3% → 34.3% | 23.5% → 33.1% | 23.6% → 48.2% | 58.6% → 64.5% | pass |
| TENT | 16.3% → 34.8% | 23.5% → 33.7% | 23.6% → 49.3% | 58.6% → 64.7% | pass |

The pipeline passes on the model TENT was designed for. LeViT's fog "CHECK" is therefore a real LeViT result.

### E2: main comparison, batch 64

| Method | snow | frost | fog | brightness | mean | vs no adapt. | vs Norm | collapse | confidence | entropy |
|---|---|---|---|---|---|---|---|---|---|---|
| No adaptation | 16.9% | 23.6% | 24.6% | 59.3% | 31.1% | | | 7.8% | 46.3% | 2.57 |
| Norm | 34.3% | 32.9% | 48.2% | 65.2% | 45.2% | +14.1 | | 0.4% | 45.2% | 2.75 |
| TENT | 40.6% | 37.4% | 53.4% | 66.3% | 49.4% | +18.3 | +4.2 | 0.4% | 51.9% | 2.28 |

Macro F1 (%), snow / frost / fog / brightness: no adaptation 18.4 / 25.3 / 26.7 / 58.9; Norm 33.7 / 32.7 / 47.2 /
64.2; TENT 39.5 / 36.9 / 52.2 / 65.2. Model size: 25.6M parameters, 53,120 adapted by TENT (0.21%), 53 BatchNorm2d,
97 MB.

**Measured**
- Norm gives +14.1 points and TENT adds a further +4.2 (snow +6.3, frost +4.5, fog +5.2, brightness +1.1). TENT
  improves every corruption. This is the reverse of LeViT, where TENT is worse than Norm on fog (−28 points).
- TENT behaves as designed: entropy falls (2.57 → 2.28) and confidence rises, while Norm raises entropy slightly.

### E3: batch-size sweep (mean accuracy, collapse rate in brackets)

| Method | bs 1 | bs 2 | bs 4 | bs 16 | bs 64 |
|---|---|---|---|---|---|
| No adaptation | 31.1% | 31.1% | 31.1% | 31.1% | 31.1% |
| Norm | 0.2% (66.5%) | 11.8% (3.1%) | 30.0% (0.7%) | 42.6% (0.4%) | 45.2% (0.4%) |
| TENT | 0.2% (65.4%) | 11.9% (2.9%) | 32.2% (0.6%) | 46.8% (0.4%) | 49.4% (0.4%) |

**Measured**
- ResNet-50 tolerates smaller batches than LeViT: TENT beats no adaptation from batch 4 (32.2% vs 31.1%) and Norm
  from batch 16, against LeViT's barely-positive result at 16. TENT beats Norm at batch 4, 16 and 64 (+2.2, +4.2,
  +4.2); at batch 2 they are equal.
- Batch 1 fails on both models (about chance, 0.1–0.2%). ResNet-50 collapses to one class for 52–77% of the
  predictions per window; LeViT for 100%.

### E4: cost (RTX 3060 Ti)

| Method | batch | plain ms | total ms | p95 ms | fwd / bwd / step ms | images/s plain / adapt | activation MB |
|---|---|---|---|---|---|---|---|
| No adaptation | 1 | 10.14 | 8.18 | 10.43 | | 99 / 122 | 11 |
| Norm | 1 | 7.42 | 11.25 | 11.65 | | 135 / 89 | 11 |
| TENT | 1 | 8.17 | 35.97 | 42.29 | 19.36 / 14.70 / 1.00 | 122 / 28 | 90 |
| No adaptation | 64 | 87.01 | 87.21 | 87.23 | | 736 / 734 | 637 |
| Norm | 64 | 87.36 | 94.13 | 94.39 | | 733 / 680 | 637 |
| TENT | 64 | 87.32 | 215.07 | 216.99 | 93.96 / 119.01 / 0.98 | 733 / 298 | 5,272 |

**Measured**
- TENT costs 2.5× the time per batch at batch 64 (215 vs 87 ms) and cuts throughput from 733 to 298 images/s. The
  backward pass is the largest part (119 ms). Norm costs +8%.
- TENT needs about 4.6 GB more activation memory than plain inference at batch 64 (5,272 vs 637 MB), against
  about 1.6 GB on LeViT. ResNet-50 is the more memory-hungry model to adapt, even though LeViT is the faster one
  to run (1,816 vs 736 images/s plain at batch 64).
- **Do not compare the peak-MB columns across models:** ResNet-50's profile held 15 preloaded batches, LeViT's held
  60. Compare the activation columns. Batch-1 timings are noisy (for example no adaptation 8.2 ms vs plain 10.1 ms).

### E6: over the batch-64 stream (first → last 500-image window)

| Method | corruption | accuracy | entropy |
|---|---|---|---|
| Norm | snow | 35.4% → 31.8% | 3.37 → 3.41 |
| Norm | fog | 49.2% → 48.0% | 2.72 → 2.76 |
| TENT | snow | 35.4% → 43.8% | 3.36 → 2.38 |
| TENT | frost | 32.0% → 36.8% | 3.53 → 2.55 |
| TENT | fog | 49.8% → 56.4% | 2.71 → 1.80 |
| TENT | brightness | 62.0% → 64.6% | 1.55 → 1.32 |

TENT keeps improving over the stream on all four corruptions while Norm stays flat. On LeViT, TENT's fog accuracy
falls from 50.6% to 22.6%. ResNet-50 has not converged after 10,000 images (the curve is still rising).

### E7: BatchNorm statistics (2,048 images)

Variance shift, first layers (training standard deviations): fog's `bn1` 1.95 and `layer1.0` 1.37, against 0.35–0.65
and 0.34–0.58 for snow, frost and brightness. The shift falls with depth (fog `layer4`: about 0.35). **Same pattern
as LeViT** (stem 1.76 for fog against 0.45–0.56). Noise halves each time the batch size quadruples, as on LeViT.
The direction of the shift (shrink or grow) was only measured for LeViT: `analysis/variance_sign.py` is LeViT-only.

### E8: learning-rate sensitivity (TENT, batch 64)

| lr | snow | frost | fog | brightness | mean | vs Norm |
|---|---|---|---|---|---|---|
| 0.00001 | 34.7% | 33.2% | 48.6% | 65.3% | 45.5% | +0.3 |
| 0.000025 | 35.3% | 33.6% | 49.2% | 65.4% | 45.9% | +0.7 |
| 0.0001 | 37.7% | 35.3% | 51.0% | 65.8% | 47.5% | +2.3 |
| 0.00025 (published) | 40.6% | 37.4% | 53.4% | 66.3% | 49.4% | +4.2 |
| 0.001 | 46.3% | 40.0% | 56.7% | 67.3% | 52.6% | +7.4 |

**Measured:** accuracy rises with every learning-rate increase, on all four corruptions, and TENT at the smallest
rate is about equal to Norm (+0.3). The published rate is not the best one for ResNet-50 on this data (0.001 is
3.2 points better). On LeViT no learning rate beats Norm.

### E9: size of TENT's updates (batch 64)

| Corruption | first gradient | mean gradient | max gradient | mean update | accuracy |
|---|---|---|---|---|---|
| snow | 5.8 | 5.95 | 10.4 | 0.0051 | 40.6% |
| frost | 6.55 | 6.16 | 9.71 | 0.0050 | 37.4% |
| fog | 6.03 | 5.58 | 8.29 | 0.0048 | 53.4% |
| brightness | 3.65 | 3.77 | 7.25 | 0.0028 | 66.3% |

**Measured:** gradients are about 4–10 on every corruption, with no spike. LeViT on fog starts at 12,800 (about
2,000× larger) and its mean update is 0.32, against 0.005 here. **This is the clearest ResNet-50 vs LeViT
difference we have.** Fog shifts the early statistics by a similar amount in both models (E7), so the spike is not
simply caused by that shift.

### Comparison with TENT's paper (error %, severity 5, ResNet-50)

Paper values are from the appendix table for ImageNet-C (Table 9, online Tent). **They were read through a tool that
reported garbled column headers and mapped them to the standard corruption order, so check them against the
paper before quoting them.** Ours are 100 − accuracy at batch 64 on 10,000 images.

| | snow | frost | fog | brightness |
|---|---|---|---|---|
| Source: paper / ours | 84.5 / 83.1 | 77.9 / 76.4 | 79.6 / 75.4 | 42.5 / 40.7 |
| BN (our Norm): paper / ours | 66.3 / 65.7 | 67.1 / 67.1 | 52.7 / 51.8 | 34.9 / 34.8 |
| Tent: paper / ours | 53.8 / 59.4 | 59.9 / 62.6 | 43.3 / 46.6 | 32.2 / 33.7 |

**Measured:** Norm matches the paper's BN within 1 point on every corruption. Source is 1.4–4.2 points better than
the paper's. Tent is 1.5–5.6 points worse than the paper's.

**Interpretation (hypothesis, tested below):** Norm has no learning, so it reproduces. TENT keeps improving over the
stream (E6), and the paper's stream is the full 50,000 images per corruption (782 batches), against our 10,000
(157 batches).

**Rerun on the full stream (50,000 images per corruption, batch 64; `resnet50full`)**

| Error % | snow | frost | fog | brightness |
|---|---|---|---|---|
| Source: paper / ours | 84.5 / 83.4 | 77.9 / 76.9 | 79.6 / 76.0 | 42.5 / 40.9 |
| BN (our Norm): paper / ours | 66.3 / 65.7 | 67.1 / 67.0 | 52.7 / 52.1 | 34.9 / 34.8 |
| Tent: paper / ours | 53.8 / 52.8 | 59.9 / 58.9 | 43.3 / 42.6 | 32.2 / 32.6 |

In accuracy: no adaptation 16.6 / 23.1 / 24.0 / 59.1 (mean 30.7), Norm 34.3 / 33.0 / 47.9 / 65.2 (45.1), TENT
47.2 / 41.1 / 57.4 / 67.4 (53.3, +22.6 over no adaptation, +8.2 over Norm). TENT entropy 1.78, collapse 0.3%.

**Measured:** Norm is within 0.6 of the paper on every corruption, TENT within 1.0 (it is 0.4 worse on brightness
and 0.7 to 1.0 better on the others), Source within 1.1 to 1.6 except fog (3.6 better). At 10,000 images TENT was
1.5 to 5.6 worse than the paper; at 50,000 the gap is gone. The paper's table headers were garbled when read, so
the column mapping is inferred, but the agreement in all four columns for all three methods supports it.
**Interpretation:** the ResNet-50 baseline reproduces the paper, and the earlier gap was stream length: TENT's gain over
Norm is +4.2 points at 10,000 images and +8.2 at 50,000 (final-window accuracy keeps rising: snow 52.2%, frost
45.8%, fog 63.4%, brightness 73.0%).

**Consequence for the study:** at 10,000 images the working-case TENT numbers understate what TENT reaches. The LeViT
fog failure starts in the first batches, so it does not depend on stream length, but LeViT's small TENT gains on
snow and frost, and the other models' TENT-vs-Norm gaps, could grow with a longer stream. Proposal: report E2 at
50,000 images for all four models as the headline table, and keep 10,000 images for the sweeps (E3, E8, E10).

### Open after this round
- ~~The 50,000-image rerun~~ Done: ResNet-50 TENT now matches the paper within about 1 point (see the comparison).
- Verify the paper numbers (Table 9) by eye (column mapping was inferred).
- Decide the stream length for the headline table (see the note under the comparison).
- Variance direction for ResNet-50 (`variance_sign.py` is LeViT-only), if still wanted.
- ConvNeXt-Tiny and ViT-B (teammates).

---

## Norm and TENT: sources and implementation check (2026-11-13, Ashwin)

What our "Norm" is and where it comes from. Read through a text-extraction tool (abstracts and method sections, plus the
authors' code on GitHub); **check quotes against the PDFs before citing**.

| Source | What it does | Relation to our Norm |
|---|---|---|
| AdaBN, Li et al. 2016 (arXiv 1603.04779) | Replaces each BatchNorm layer's source statistics with the target domain's, computed once over the target data and then fixed; parameter-free | Origin of the idea; statistics are fixed per domain, ours are per batch |
| Schneider et al., NeurIPS 2020 (arXiv 2006.16971) | Per test batch, mixes training statistics (as a prior, pseudo sample size N) with the batch's; N = 0 uses the batch only ("training mode for all BN layers"); no gradient updates; works with few samples | Our Norm = their method with N = 0 |
| Nado et al. 2020 (arXiv 2006.10963) | Prediction-time batch normalization: statistics recomputed for each test batch, no gradient updates, no mixing; studied down to about 100 images per batch | Our Norm. Our batch 1 to 16 results (E3) go below what they studied |
| Wang et al., ICLR 2021 (TENT, arXiv 2006.10726) | TENT = test-batch statistics ("the statistics are estimated from the data") plus entropy-minimizing updates of scale and shift (gamma, beta); the "BN" baseline in its tables cites Schneider and Nado | Norm is TENT's first half and its BN baseline |

**Comparison with the authors' code** (github.com/DequanWang/tent: `norm.py`, `tent.py`, read directly):
- Same: Norm sets every BatchNorm layer to training mode (batch statistics in the forward pass) with eps 1e-5 and momentum 0.1, and
  leaves running buffers on by default (they update but do not affect the output in training mode). TENT removes the running
  buffers (`track_running_stats = False`, running mean and variance `None`), trains only scale and shift, returns the prediction
  from before `optimizer.step()`, and defaults to `steps=1`, `episodic=False`. Ours matches on each point.
- Different: (1) their code handles only `nn.BatchNorm2d`; ours handles every normalization type, which LeViT (60 BatchNorm1d, 4
  BatchNorm2d) and the LayerNorm models need. Their code on LeViT would adapt only the 4 BatchNorm2d stem layers. We follow the
  paper's description of adapting all normalization layers. (2) their TENT calls `model.train()` on the whole model; ours puts
  only the normalization layers in training mode. (3) their Norm has `reset_stats` and `no_stats` options (default off); ours does not.
  (4) the repo gives no ImageNet-C settings ("coming soon"), so SGD, momentum 0.9, lr 0.00025 at batch 64 come from the paper.
- The paper's text says the statistics "are updated by moving averages on the test data". We read this as describing PyTorch's
  running buffers, which do not change the predictions in training mode (our inference, not stated in the paper).

**Checked on our code** (small model): Norm's output equals normalizing with the batch's own mean and variance by hand; its running
mean changes between calls but the output does not; TENT's output matches too and has no running buffers. The batch-1 head fix
and the stage swap (`bn_stats.py`) keep chosen layers on training statistics in evaluation mode; this is used only there.

## E13: seed repeats (2026-11-13, Ashwin)

E2 (batch 64, 10,000 images per corruption) with seeds 0, 1 and 2. A seed changes which 10,000 images are drawn and how they are grouped
into batches. Mean accuracy over the four weather corruptions; std over the three seeds in accuracy points (whether sample or
population std is not stated by `summarize.py`; with three seeds the std itself is uncertain). Run on the VM; seeds 1 and 2 are `*_e13_*` runs.

| model | method | seeds | mean accuracy | std |
|---|---|---|---|---|
| ResNet-50 | No adaptation | 3 | 30.8% | 0.32 |
| ResNet-50 | Norm | 3 | 45.3% | 0.13 |
| ResNet-50 | TENT | 3 | 49.6% | 0.19 |
| LeViT-256 | No adaptation | 3 | 50.1% | 0.16 |
| LeViT-256 | Norm | 3 | 54.5% | 0.04 |
| LeViT-256 | TENT | 3 | 42.4% | 6.90 |

**Measured**
- ResNet-50 and Norm barely move with the seed (std 0.04 to 0.32). TENT's gain over Norm on ResNet-50 (+4.3) is more than 20 times the std.
- LeViT's TENT mean over the three seeds is 42.4%, against 47.7% for seed 0 alone, and its std is 6.9 points: the failure's size depends on which
  images and batches are drawn. The other two seeds average about 39.8% (derived from the mean and seed 0), well below no adaptation (50.1%) and Norm (54.5%).
- LeViT's no-adaptation and Norm results are stable (std 0.16 and 0.04), so Norm's +4.4 over no adaptation holds across seeds.

**Interpretation:** the direction of the LeViT result (TENT worse than Norm and than no adaptation) holds, and its size does not: the report
uses seed 0 (47.7%, fog 26.7%; see the decision below) and states in one sentence that the three-seed mean is 42.4% ± 6.9, so seed 0 is the mild case. A wide spread is what a step-size instability
would produce, since a runaway update depends on which images arrive first (our reading, not tested).

**Not covered:** the table gives one mean per method, not per corruption, so it does not show whether LeViT's small gains on snow (+0.8) and
frost (+0.2) over Norm survive a seed change, and the stable-learning-rate runs (E8, 1e-6 and lower) were not repeated.
Per-seed, per-corruption numbers are in the seed 1 and 2 run folders.

## Decisions and report plan (2026-11-14, updated 2026-11-15, Ashwin)

**Decisions**
- **Single seed.** All report tables and figures use seed 0, for simplicity. E13 appears once, as a sentence in the limitations: ResNet-50 and Norm vary by under 0.35
  points, LeViT's TENT averages 42.4% ± 6.9 over three seeds, so seed 0's 47.7% is on the mild side. "TENT below Norm on all three seeds" is inferred from the mean
  and std; check the per-seed numbers in the seed 1 and 2 run folders before writing it.
- **Online TENT only.** No held-out protocol; TENT adapts online as published.
- **Root cause not pursued.** The course guidelines ask why we think the method fails, not a proven root cause; the open question (why LeViT's first fog gradient is about 12,800)
  is stated as a limitation. Untested candidates: BatchNorm inside LeViT's attention blocks; an interaction between fog's low contrast and the architecture.
- **Report text leaves out the layer-level follow-ups (F1-F3)** (2026-11-15): they made the explanation harder to follow. They stay in this file and the experiment list.
- **Experiments dropped from the plan** (2026-11-15): E10 (its one result, head fix turns LeViT fog 26.7% into 1.3% at batch 64, can be one sentence), E11 and option A
  on LeViT and ResNet-50 (they apply to LayerNorm models; the ViT-B teammate ran E11, see below). **E12 is kept** (accuracy per severity; not run yet).
- **Raw entropy/loss figure added** (2026-11-15): no adaptation at severities 1-5, as Figure 2 of the TENT paper (section below).

**Our answer for LeViT (what the report claims)**
1. TENT matches Norm on snow, frost and brightness and fails on fog (26.7% against Norm 54.8%, no adaptation 48.3%); over the stream fog accuracy falls from 50.6% to 22.6% as entropy rises.
2. The cause is TENT's updates, not the batch statistics (Norm is fine), and not a bad starting point: before adaptation entropy tracks loss on fog as on the other corruptions.
3. It is a step-size instability: stable at lr 1e-6 or lower, fails from 1e-5; the published rate is about 250 times 1e-6, the largest rate we tested that stayed stable; the first fog gradient is about 12,800.
4. (Not in the report text.) The damage comes from updating the early and middle layers (stem, first stage, second stage); updating only the last stage or heads stays at Norm's level. No single layer is the cause.
5. ResNet-50 has the same fog shift with a normal gradient (about 6), so the shift alone does not explain it.
6. At the stable rates TENT only ties Norm; no rate beats it on the mean; Norm costs about 7% extra time against 2.8 times for TENT, so Norm is the better choice on LeViT.

**Claim strength under one seed.** Large margins, safe as stated: ResNet-50 gain (+4.2, +8.2 at 50,000), Norm +4.4 on LeViT, TENT below Norm on LeViT, longer stream does not rescue, step-size
instability, the 12,800 gradient, small-batch collapse. Wording care: say "no better than Norm" at stable rates (a 0.1-point gap on the mean, 0.4 on fog); do not present LeViT's +0.8 (snow)
and +0.2 (frost) over Norm as gains; say the failure is "consistent with" the large gradient, not "caused by" it; for ResNet-50 claim only that its updates stay well behaved, not why TENT adds accuracy.
Not claimed: why the gradient is so large; the batch-1 explanation (hypothesis). Not yet verified: the paper-table column mapping and the Norm citations.

**Against the course rubric (Sections 3 to 6)**
- Metrics are sufficient: accuracy (primary), macro precision/recall/F1 (low value at about 10 images per class), collapse, entropy, confidence, cost, raw entropy/loss.
- **Gap: representative successes and failures.** Section 4 asks for them; the images (E6's third output, `analysis/qualitative.py`) are not produced yet. Include images TENT fixed as well as ones it broke (ResNet-50 fog beside LeViT fog).
- ConvNeXt-Tiny is not run. ViT-B is run by a teammate (below).
- Report: 4 to 6 pages excluding references; sections 1 to 6 as in the guidelines; README for the code.

## Protocol update (2026-11-18, group decision)

- Four models: ResNet-50, LeViT-256, ViT-B/16 and ConvNeXt-Large (`convnext_large.fb_in22k_ft_in1k`, 224 × 224, config `cfgs/convnext_weather.yaml`). ConvNeXt-Tiny is no longer planned.
- One standard protocol for all four models: `docs/standard_protocol.md`. Figures, tables and metrics: `docs/figures_and_metrics.md`.
- E12 (severity sweep, severities 1-4, with gradient logging on the TENT runs) is now a standard experiment for all four models.
- The independent study by a teammate (`main.pdf`: ConvNeXt-Large and ResNet-RS-420, 1,000 images, batch 16, all severities) uses a different protocol, so its numbers are not combined with ours. The comparison is in `docs/experiment_comparison.md`.

## ViT-B/16 (teammate, 2026-11-14): pointer

Full results and protocol: `docs/results/vitb_weather_mps.md`. Model `vit_base_patch16_224.orig_in21k_ft_in1k` (LayerNorm only, so no adaptation is also the Norm baseline);
TENT adapts 38,400 parameters (0.044%).

- E2 (batch 64, 10,000 images, seed 0): no adaptation 46.9% → TENT 54.2% (+7.3). **TENT helps on every corruption, fog most** (37.6% → 50.4%, +12.8), the opposite of LeViT.
- E9: fog's gradient is the same size as snow's and frost's (mean about 6), unlike LeViT's 12,800.
- E8: 2.5e-4 gives the best mean; at 1e-3 snow and frost collapse (most common class 56.5% and 34.0% of predictions) while fog keeps improving.
- E3: mean accuracy within 0.3 points from batch 1 to 64 (with learning rate scaled by batch/64), since LayerNorm needs no batch statistics.
- E11: freezing the final LayerNorm changes mean accuracy by at most 0.2 points.

**Caveats before comparing with LeViT and ResNet-50:** run on an Apple M5 (MPS, BF16 autocast), not the RTX GPU, so E4 times are not comparable. The images come from a
Hugging Face mirror of ImageNet-C, but they are the same images in the same order as ours: `vitb_raw_source` on the VM's copy matches the teammate's E2 no-adaptation accuracy within 0.02 points per corruption (2026-11-16). All three configs scale the learning
rate by batch/64 (`experiment.lr_scale_batch: true`), so the E3 sweeps use the same rule.

## Raw entropy and loss without TENT, severities 1-5 (2026-11-15, ViT-B added 2026-11-16, Ashwin)

No adaptation on ResNet-50 and LeViT-256, all four weather corruptions at severities 1-5, 10,000 images per split (seed 0, same images as E2). Runs `levit_raw_source` and `resnet50_raw_source`, which save each image's loss (new field). Full tables and figures: `docs/results/raw_entropy_loss_2026-11-15.md`.

**Measured**
- Severity 5 reproduces E2's no-adaptation accuracy exactly (LeViT 50.1%, ResNet-50 31.1%), so saving the loss changed nothing else.
- Mean entropy tracks mean loss almost perfectly across the 20 corruption-severity splits: Spearman rho 1.00 (ResNet-50) and 0.99 (LeViT), as in Figure 2 of the TENT paper.
- LeViT's fog splits lie on the same trend as the other corruptions. Without adaptation fog is not LeViT's hardest corruption (48.3% at severity 5, against 40.5% snow and 40.2% frost).
- Per image, wrong predictions occur at every entropy, including confidently wrong ones; fog does not look different from snow or frost.
- ViT-B (`vitb_raw_source`, 2026-11-16): rho 1.00. Severity 5 matches the teammate's ViT-B E2 within 0.02 points per corruption, so both ImageNet-C copies give the same images in the same order. Fog at severity 5 is ViT-B's hardest split (37.6%), yet TENT helps it most there (+12.8); on LeViT fog is a middling split and TENT breaks it. Difficulty before adaptation does not predict the failure.

**Interpretation:** before adaptation, entropy is a sensible stand-in for loss on LeViT fog, and fog is not especially hard. The fog failure arises during the updates (E8 step size, E9 gradient size), not from a bad signal at the start. Our rho is not comparable in size with the paper's 0.61 (4 corruptions here, 15 there; severities within a corruption rise together).

## Engineering notes found along the way

| Date | Issue | Status |
|---|---|---|
| 2026-11-11 | `--set adapt.lr=1e-5` was read as text, because YAML 1.1 needs a decimal point (`1.0e-5`), and validation then crashed | Fixed: exponent numbers in `--set` are parsed as floats, with a test |
| 2026-11-11 | E5A had no Norm + blend control, so blending's gain would have been credited to TENT | Fixed on 2026-11-11, then removed on 2026-11-12 with the modifications |
| 2026-11-11 | `matplotlib` isn't in `pyproject.toml`: one test is skipped, and `uv sync` removes it | Workaround: run `uv run --no-sync --with matplotlib …` for the plotting script and the tests (in the README). Adding it to `pyproject.toml` needs `uv lock` from a machine that can reach download.pytorch.org |
| 2026-11-11 | The blended BatchNorm is hand-written (about 3× slower than fused BatchNorm under TENT) | No longer relevant: blending was removed on 2026-11-12 |
| 2026-11-11 | VM setup: `uv sync` installs CPU PyTorch by default. Use `uv sync --no-default-groups --group cu130 --group dev` and `uv run --no-sync` | Documented here |
| 2026-11-12 | Gradient size per update (E9) wasn't logged | Added: `experiment.log_gradients: true` records the gradient norm and parameter change of every TENT update via optimizer hooks (`Tent` untouched); written to `metrics.csv` and the predictions files |
| 2026-11-12 | Macro precision, recall and F1, and the model-size table, weren't computed | Added to `analysis/summarize.py`, from the saved predictions and `results.json` (no reruns needed) |
| 2026-11-12 | Old run folders from dropped experiments would mix into the summary | Move them aside on the VM: `mkdir -p outputs_old && mv outputs/levit_dbg_* outputs/mobilenetv2_* outputs/levit_e5a_* outputs_old/` |
| 2026-11-13 | E4's peak MB includes about 2.2 GB of preloaded input batches (10 warm-up + 50 timed batches × 38.5 MB at batch 64), so peak-MB ratios are inflated. On ResNet-50 this made the TENT batch-64 profile run out of memory on the 8 GB card, while the normal TENT batch-64 run (E8) fits | Report activation MB, not peak ratios. For ResNet-50: `--set experiment.profile_batches=10 --set experiment.warmup_batches=5` on that one run, and say so in the report |
