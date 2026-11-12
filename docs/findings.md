# Findings log: Optimizing TENT for Edge Devices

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
| Models | `levit_256.fb_dist_in1k` (64 BatchNorm layers), `mobilenetv2_100.ra_in1k` |
| TENT | SGD, momentum 0.9, lr 0.00025 at batch 64 (scaled linearly with batch size), 1 step per batch, reset before each corruption |
| Head fix | on: LeViT's two pooled BatchNorms (`head.bn`, `head_dist.bn`) keep their training statistics and are not trained |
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
