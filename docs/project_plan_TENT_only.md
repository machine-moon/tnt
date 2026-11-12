# COMP 4102 Final Project: Optimizing TENT for Edge Devices

Test-time adaptation under weather corruption on edge models (TENT-only version).
Due **Nov 26, 2026**. Report 4 to 6 pages (excluding references). Possible Q&A Dec 2 to 11.
Compute: 2 × RTX 3070 Ti (8 GB each).
Results and findings so far are logged in [findings.md](findings.md); add every new result there.

Items marked **(verify)** must be checked against the source before they go in the report.

---

## 1. Problem

Image classifiers on edge devices, such as cameras and robots, lose accuracy when conditions change, for example in snow, and usually can't be retrained. Test-time adaptation (TTA) adjusts the model using the unlabelled images it receives. The classic method, TENT, is cheap (one extra backward pass per update) but becomes unstable with the small batches typical of edge devices, because BatchNorm statistics computed from a few images are unreliable. Edge devices also have little spare compute, so any fix has to stay cheap. This project optimizes TENT itself for edge use: keeping it stable at small batches while cutting its compute cost, using only cheap changes.

## 2. Research question

**How can TENT be optimized for an edge model (LeViT-256), so that it stays accurate at the small batch sizes edge devices use while costing as little extra compute as possible?**

"Optimized" has two sides, measured together: **stability** (accuracy at small batches, no collapse) and **cost** (throughput, latency and memory).

Sub-questions:

1. **Baseline:** at what batch size does plain TENT fail on LeViT-256, and how does that compare with MobileNetV2 (BatchNorm CNN) and EdgeNeXt-Small (LayerNorm)?
2. **Cause:** how much of the failure comes from the BatchNorm statistics alone (Norm) versus the gradient update, and which LeViT layers break first? (This tells us what to optimize.)
3. **Stability optimization:** does blending training and test BatchNorm statistics prevent the small-batch failure, and at what blend?
4. **Cost optimization:** how much throughput does updating only every k batches gain, and how much accuracy does it give up?
5. **Combined:** which combination of blend and k gives the best accuracy for the cost on LeViT-256, and how much better is it than plain TENT at small batches?

Course fit: "investigate an existing method's behaviour" plus "modify an existing method and study the effect".

## 3. Scope

| In scope | Out of scope |
| --- | --- |
| Image classification (1,000 ImageNet classes) | Detection, segmentation |
| ImageNet-C weather corruptions (synthetic) | Real camera or driving footage |
| Pretrained models, no retraining | Training or fine-tuning models |
| Timing on a desktop GPU (relative cost) | Timing on real edge hardware |
| TENT, Norm, two TENT modifications | Other TTA methods |

---

## 4. Models

| Model | Normalization | Role | Notes |
| --- | --- | --- | --- |
| LeViT-256 | BatchNorm (transformer) | **Edge model studied** | timm `levit_256` (distilled ImageNet-1k weights; pin the exact tag, verify). 224 px input |
| MobileNetV2 | BatchNorm (CNN) | Edge CNN: same normalization as LeViT, different architecture. Is the failure about BatchNorm or about transformers? | timm `mobilenetv2_100.ra_in1k` (pin the tag). 224 px. Its last BatchNorm acts on the 7×7 map before pooling, so batch 1 should run without a head fix (check with one batch-1 forward in adaptation mode) |
| EdgeNeXt-Small | LayerNorm | **Edge LayerNorm control:** same class of model, no batch statistics | timm `edgenext_small` (pin the tag, verify). Confirm with `parameter_summary` that it uses LayerNorm and no BatchNorm. Runs at batch 1 without a head fix |

**How the models fit together:** three small edge models. LeViT vs MobileNetV2 (both BatchNorm) tests transformer vs CNN; LeViT and MobileNetV2 vs EdgeNeXt (BatchNorm vs LayerNorm) tests whether the small-batch failure comes from BatchNorm statistics. All three fit easily in 8 GB at batch 64, and every model runs every experiment that applies to it. Why EdgeNeXt is included is explained in section 4A.

**LeViT-256 specifics**
- A transformer that uses BatchNorm instead of LayerNorm everywhere, including inside attention (`Linear` + `BatchNorm1d` on tokens). About 64 BatchNorm layers
- **Token BatchNorms** (62 layers) see `[batch × tokens, channels]`, so they still have many values per channel at batch 1 (196 → 49 → 16 tokens across stages). The last stage's 16 tokens give noisy statistics
- **Two heads** (`head` and `head_dist`, from distillation training), averaged at test time. TENT's loss runs on the averaged logits
- **Head fix (required):** each head is `BatchNorm1d(512)` + `Linear` on the pooled vector `[batch, 512]`. At batch 1 in adaptation mode it crashes ("Expected more than 1 value per channel when training"); at batch 2 every feature becomes exactly ±1. Keep both head BatchNorms in eval mode on training statistics, and don't adapt them

### 4A. Why include EdgeNeXt-Small

**The gap it fills.** LeViT-256 and MobileNetV2 both use BatchNorm. If TENT fails on both at small batches, that alone can't tell us *why*: the failure could come from BatchNorm's batch statistics, or from TENT's update itself (an entropy loss averaged over very few images). Without a model that lacks batch statistics, the project can show *that* TENT fails on edge models, but not what causes it, and so not whether blending is the right fix.

**What EdgeNeXt adds.** EdgeNeXt-Small is an edge model that uses **LayerNorm**, which normalizes each image by its own statistics, so it doesn't depend on batch size. On it, TENT only updates scale and shift; there are no batch statistics to go wrong. That separates the two possible causes:

| Result on EdgeNeXt at batch 1 to 2 | What it tells us about the BatchNorm models |
| --- | --- |
| Accuracy holds up (no collapse) | The failure on LeViT and MobileNetV2 comes from **BatchNorm statistics**. This supports blending (Modification 1) as the right fix |
| Accuracy also drops | Part of the failure comes from **the update itself** (noisy gradients from one or two images). Blending alone won't fully fix the BatchNorm models, and update every k may matter more |

Either result is useful, and either one directly shapes the conclusion.

**Why EdgeNeXt rather than a large LayerNorm model such as ViT-B.**

| | EdgeNeXt-Small | ViT-B/16 (not used) |
| --- | --- | --- |
| Edge model? | Yes: designed for edge devices | No: a large server-class model |
| Size (approx., verify) | ~5.6M params, ~1.3 GFLOPs | ~86M params, ~17.6 GFLOPs |
| Fair comparison with LeViT and MobileNetV2 | Yes: same class of model, so differences point to normalization | Weaker: it differs in size and design as well as normalization |
| Cost to run | Low | More than the other three models combined; TENT at batch 64 may not fit in 8 GB |
| Batch 1 | Runs without a head fix (checked earlier) | Runs |

One LayerNorm model is enough as the control: it shows whether the BatchNorm models' failure comes from batch statistics. We keep the core project to three small edge models for simplicity; a second LayerNorm model (ViT-B) is an optional investigation (section 8A, Option A), otherwise future work. State in the report that the LayerNorm conclusion rests on one model.

**Confidence shortcut (cheap extra check).** TENT lowers entropy, and a norm layer right before the classifier can let it do that by simply scaling features up, making predictions more confident without making them more correct. EdgeNeXt likely has a final LayerNorm before its classifier (ConvNeXt-style head; confirm from the module names). Log that layer's average scale (γ) and the average top-class probability over the stream, next to accuracy. If both rise while accuracy doesn't, TENT is taking the shortcut.

**What it costs.** One more model config and checkpoint check, and runs in experiments 1 to 6 except blending (it has no BatchNorm). EdgeNeXt is small, so the extra GPU time is modest. No new code: the harness already supports LayerNorm.

**Where it appears in the report.** One line in the method or implementation section ("EdgeNeXt uses LayerNorm, so it has no batch statistics and serves as a control"), one panel in the batch size figure (Figure 1), and one sentence in the conclusion stating which cause the results support.

**Check before relying on it (verify).**
- The exact timm tag (e.g. `edgenext_small` with ImageNet-1k weights)
- `parameter_summary(model)` lists LayerNorm and no BatchNorm. If a few BatchNorm layers turn up (for example in the stem), note where; it weakens the control slightly but doesn't break it
- The paper reference (Maaz et al., 2022) and its venue

**Fallback.** If EdgeNeXt's checkpoint causes problems, ConvNeXt-Atto (also small, also LayerNorm) fills the same role.

## 5. Dataset

- **ImageNet-C, weather subset only:** snow, frost, fog, brightness (`weather.tar`, [Zenodo record 2235448](https://zenodo.org/records/2235448); check the size when downloading)
- **Severity 5** as the main setting (severity 3 only if time allows)
- **Fixed, seeded subset of 10,000 images per corruption**, same images in the same order for every model and method (the **test subset**)
- **Separate tuning subset of 2,000 images per corruption**, disjoint from the test subset, used only to choose alpha and k for Modified TENT (so the final settings aren't tuned on the test images)
- ImageNet-C is built from the ImageNet validation set, so the pretrained models never saw these images

## 6. Methods

| Method | What it does | Role |
| --- | --- | --- |
| No adaptation | Pretrained model, unchanged | Starting point: how much the weather costs |
| Norm | Recomputes BatchNorm statistics from each test batch; no gradient updates | Isolates the effect of the statistics alone |
| TENT (ICLR 2021) | Norm + updates normalization layers' scale and shift by minimizing prediction entropy, one gradient step per batch | Method studied |
| TENT + blended statistics | BatchNorm uses a mix of training and batch statistics | Modification 1: stability |
| TENT, update every k batches | Full update on 1 batch in every k; prediction only on the others | Modification 2: cost |
| **Modified TENT** | Both modifications together, with alpha and k chosen on the tuning subset (experiment 5c) | The optimized TENT: compared with the other methods in experiments 2 and 3 |

**On EdgeNeXt (LayerNorm)**, there are no batch statistics: Norm is the same as No adaptation, blending doesn't apply, and Modified TENT is TENT with update every k only.

### TENT in one update

```python
# per test batch x
out = model(x)                      # forward pass (this is the prediction); BN uses batch statistics
loss = entropy(softmax(out)).mean() # how unsure the model is, averaged over the batch
loss.backward()
opt.step(); opt.zero_grad()         # one SGD step on the norm layers' scale and shift
return out
```

### Modification 1: blended BatchNorm statistics

For every BatchNorm layer, normalize with a mix of the stored training statistics and the current batch's statistics:

```python
mu  = alpha * bn.running_mean + (1 - alpha) * batch_mean
var = alpha * bn.running_var  + (1 - alpha) * batch_var
```

| alpha | Statistics used |
| --- | --- |
| 0 | Batch statistics only (plain TENT) |
| 0.5 | Half and half |
| 0.8, 0.95 | Mostly training statistics, nudged toward the test data |
| 1 | Training statistics only (TENT updates scale and shift only) |

Small batches give noisy batch statistics; a higher alpha trades some adaptation for stability. Based on Schneider et al. (NeurIPS 2020); cite it. About 20 lines.

### Modification 2: update every k batches

The model predicts on every batch, but runs the backward pass and update only on 1 batch in every k.

| k | Update on | Approximate cost per image |
| --- | --- | --- |
| 1 | Every batch (plain TENT) | Full TENT cost |
| 2 | Every 2nd batch | About halfway to plain inference |
| 5 | 1 batch in 5 | Close to plain inference |
| 10 | 1 batch in 10 | Very close to plain inference |

Bigger k means cheaper but possibly slower to adapt. The question is how big k can get before accuracy drops. About 10 lines.

**Variables**

| Name | Meaning |
| --- | --- |
| `x` | One batch of test images |
| `out` | The model's raw outputs (logits); returned as the prediction |
| `alpha` | Blend weight between training and batch statistics |
| `k` | Update on 1 batch in every k |
| `running_mean`, `running_var` | BatchNorm statistics stored during training |
| `batch_mean`, `batch_var` | Statistics of the current test batch |

---

## 7. Metrics

| Metric | Unit | What it measures |
| --- | --- | --- |
| Top-1 accuracy | % | How often the top prediction is correct, per corruption and averaged |
| Plain inference time | ms per image | Unadapted model, no gradients: the fastest possible baseline |
| Prediction latency | ms per image | Time until the adapted model gives its answer (the forward pass) |
| Throughput | images per second | Full cost including the update: batch size ÷ total time per batch |
| Peak GPU memory | MB | Memory used during adaptation |
| Collapse rate | % | Share of predictions going to the single most common class (near 100% = collapse) |
| Calibration error (ECE), optional | % | Whether confidence matches how often the model is right |

For the modifications, the key comparisons are **accuracy recovered vs. alpha** (stability) and **accuracy lost vs. throughput gained** (cost), relative to plain TENT.

**Timing rules:**
- Call `torch.cuda.synchronize()` before stopping each timer
- Skip the first few batches (warm-up)
- Report the median over many batches
- Same GPU for every method

---

## 8. Experiments

Fixed for every run: ImageNet-C weather, severity 5, seeded 10k-image subset per corruption, pretrained ImageNet-1k weights, TENT's optimizer settings (SGD, momentum 0.9) with the learning rate scaled with batch size (verify).

| # | Experiment | Output | Priority |
| --- | --- | --- | --- |
| 1 | **Correctness check:** at batch 64 on each model, TENT (and Norm, on the BatchNorm models) beats No adaptation on snow, frost and fog (brightness barely changes); harness output matches the official TENT code on a few batches; blended BN with alpha = 0 reproduces plain TENT exactly | Confirms the code is correct (one paragraph in the implementation section) | Core, first |
| 2 | **Main comparison:** all models × No adaptation / Norm / TENT / **Modified TENT** at batch 64 | Table 1 | Core |
| 3 | **Batch size sweep:** No adaptation / Norm / TENT / **Modified TENT** at batch 1, 2, 4, 16, 64 (LeViT-256 needs its head fix) | Figure 1: accuracy vs batch size, one line per method, one panel per model | Core, headline |
| 4 | **Cost:** time split into forward/backward, peak memory, throughput, per method | Table 2 | Core |
| 5a | **Blended statistics:** alpha = 0, 0.5, 0.8, 0.95, 1 at batch 1, 4, 16 on the BatchNorm models, each with a **Norm + blend control** (same statistics, no gradient step) so the gain from blending alone is not credited to TENT's update | Figure 2a: accuracy vs alpha, one line per batch size (dashed: Norm + blend); control table with the gradient gain | Core |
| 5b | **Update every k:** k = 1, 2, 5, 10 | Figure 2b: accuracy vs throughput | Core |
| 5c | **Choose Modified TENT:** on the **tuning subset**, combine the best alpha with k = 1, 2, 5, 10 at batch 1 and 4; pick one alpha and one k per model (best accuracy for the throughput) | The Modified TENT settings used in experiments 2 and 3; Figure 2c: accuracy vs throughput, Modified TENT vs plain TENT | Core |
| 6 | **Failure cases:** images adaptation got wrong that the original got right; collapse over the stream | Figure 3 | Core |
| 7 | **BatchNorm statistics analysis:** per-layer shift (training vs weather statistics) and noise (batch vs weather statistics, at batch 1, 4, 16, 64), by depth, on LeViT-256 and MobileNetV2 | Figure 4: why small batches break, layer by layer | Core (half a day of code; forward passes only) |

**Which models run which experiments**

| Experiment | LeViT-256 | MobileNetV2 | EdgeNeXt-Small |
| --- | --- | --- | --- |
| 1. Correctness check | ✓ | ✓ | ✓ |
| 2. Main comparison | ✓ | ✓ | ✓ |
| 3. Batch size sweep | ✓ | ✓ | ✓ |
| 4. Cost | ✓ | ✓ | ✓ |
| 5a. Blended statistics | ✓ | ✓ | – (no BatchNorm) |
| 5b. Update every k | ✓ | ✓ | ✓ |
| 5c. Choose Modified TENT | ✓ | ✓ | ✓ (k only) |
| 6. Failure cases | ✓ (most examples) | ✓ | ✓ (plus the confidence-shortcut log) |
| 7. BatchNorm statistics analysis | ✓ | ✓ | – |

**Order:** experiments 2 and 3 run first for No adaptation / Norm / TENT; their Modified TENT rows are filled in once 5c has fixed alpha and k.

Optional add-on (half a day): a **streaming demo** that feeds a sequence of images switching from clean to snow, plotting running accuracy and per-frame time for no adaptation, TENT and the best modified TENT.

### 8A. Optional investigations (only after the core experiments are done)

These came up in planning and are worth investigating if time allows. None of them is needed to answer the research question. Start them only once experiments 1 to 7 are complete (after the Nov 19 freeze is met early).

#### Option A: a second LayerNorm model (ViT-B/16)

**Why.** The BatchNorm side has two models (LeViT, MobileNetV2), so every BatchNorm observation is checked on two models. The LayerNorm side has only EdgeNeXt. Adding ViT-B mirrors that: it tests whether the LayerNorm result holds regardless of model size and design.

| | EdgeNeXt-Small | ViT-B/16 |
| --- | --- | --- |
| Size (approx., verify) | ~5.6M params, ~1.3 GFLOPs | ~86M params, ~17.6 GFLOPs |
| Design | ConvNeXt-style stages on 2D feature maps, some attention in later stages | Pure transformer, 12 identical blocks, 196 tokens throughout |
| Where LayerNorm sits | Inside each block, per position on the 2D map | Before attention and before the MLP in every block ("pre-norm"), plus a final LayerNorm |
| Built for | Edge devices | Servers |

**What it would run.** Every experiment that applies to a LayerNorm model, same as EdgeNeXt: 1 to 4, 5b, 5c (k only) and 6. Not 5a or 7 (no BatchNorm).

**What to look for.**
1. **Does it hold up at small batches?** If both LayerNorm models hold up while both BatchNorm models collapse, "BatchNorm statistics cause the failure" rests on two models per side.
2. **If it degrades, is it the update?** A smaller drop at batch 1, a rising collapse rate, or the loss falling toward zero point to noisy single-image updates.
3. **The confidence shortcut.** ViT-B's final LayerNorm sits right before the classifier, so it is the clearest place to see TENT inflating that layer's scale (γ) so that confidence rises without accuracy. Log γ and average confidence over the stream.
4. **Does LayerNorm placement matter?** Combined with Option B, compare which layers are worth adapting in ViT-B (pre-norm blocks) versus EdgeNeXt (ConvNeXt-style stages).
5. **Robustness before adaptation.** Compare how much each model loses from clean ImageNet to each corruption, especially fog and brightness: per-image normalization may partly cancel global contrast changes.
6. **Does the cost saving carry over?** Whether update every k buys a similar speed-up on a large model as on a small one.

**If EdgeNeXt and ViT-B disagree.**

| Pattern at small batches | Meaning |
| --- | --- |
| Both hold up, BatchNorm models collapse | BatchNorm statistics cause the failure |
| One holds up, the other degrades | BatchNorm statistics explain the collapse, but LayerNorm models aren't immune; find the extra cause (below) |
| Both degrade | Part of the failure is TENT's update itself; update every k and fewer adapted layers matter more than blending |

Check the size of the drop too: a near-0% BatchNorm collapse against a few-point LayerNorm drop still supports the main finding. Possible causes of a disagreement, each with a quick check: the final-LayerNorm shortcut (log γ and confidence; rerun with that layer frozen), the number of adapted parameters (`parameter_summary`; adapt fewer layers), LayerNorm placement (Option B), the learning rate (rerun on the tuning subset at a smaller rate), and pretraining differences (ViT-B is often ImageNet-21k pretrained; mention only).

**Costs and risks.** Roughly +10 GPU hours across the two cards (ViT-B costs more than the other three models combined). TENT at batch 64 may not fit in 8 GB: use bf16 or cap its largest batch at 32, and state it. Owner: Member 3, alongside EdgeNeXt.

**Decision rule.** Add ViT-B only if Option B is also done (it is most useful for comparing LayerNorm placement), or if there is spare time after the core work. Otherwise, list it as future work.

#### Option B: where the normalization layers sit (which layers to adapt)

**Why.** Two norm layers of the same type can behave very differently depending on where they are in the network, and location decides much of TENT's cost on an edge device.

| Why location matters | BatchNorm models | LayerNorm models |
| --- | --- | --- |
| Late layers get noisy statistics at small batches (small feature maps, LeViT's 16-token last stage, the head) | ✓ | – (no batch statistics) |
| Different layers carry the weather shift: early layers capture colour, contrast and texture | ✓ | ✓ |
| The earliest adapted layer sets how far the backward pass runs, so it sets time and memory | ✓ | ✓ |
| A norm layer right before the classifier lets TENT lower entropy by scaling features up (the confidence shortcut) | ✓ (LeViT's head BatchNorm is already frozen) | ✓ (the final LayerNorm) |

These pull in opposite directions: the layers most useful to adapt for accuracy (early) are the most expensive (longest backward pass), which is a real edge trade-off.

**How to test it.**
- **Stage swap (forward only, cheap), on LeViT and MobileNetV2:** run Norm at batch 1, but switch one stage at a time back to training statistics. If switching the last stage recovers most of the batch-1 accuracy, that stage's noisy statistics are what break TENT. About an hour of code.
- **Which layers to adapt (Modification 3), on all models:** TENT with only some stages' scale and shift updated: all / all but the last stage / last stage only / first stage only, plus "all except the final norm layer". Measure accuracy, backward time and peak memory at batch 1, 4 and 16. About 10 lines (parameter selection by stage name).
- **Location-aware blending (extension of Modification 1):** a different alpha per depth, mostly batch statistics in early layers and mostly training statistics in late layers.
- **LayerNorm shift by depth (optional):** the same hooks as experiment 7, comparing each LayerNorm layer's input statistics on clean vs weather images.

**Added analysis questions.**
1. Which layers' statistics cause the small-batch failure (stage swap)?
2. Which layers are worth adapting for the accuracy they give versus the backward time and memory they cost?
3. Is the pattern the same in LeViT (BatchNorm inside attention) and MobileNetV2 (BatchNorm after convolutions), so a general BatchNorm rule, or LeViT-specific?
4. On the LayerNorm model(s), does freezing the final norm layer prevent the confidence shortcut?

**Costs.** About 50 extra lines of code and around 30 short runs. Owners: Member 2 (stage swap, LeViT), Member 3 (LayerNorm side).

## 9. Hypotheses

- TENT clearly beats no adaptation at batch 64 on all models
- TENT collapses on the BatchNorm models (MobileNetV2, LeViT-256) at batch 1 to 2; EdgeNeXt (LayerNorm) avoids the collapse, though it may lose some accuracy at batch 1 from noisier updates
- Norm alone already fails at batch 1 on BatchNorm models, so the failure starts in the statistics, not the update
- The batch statistics are noisiest in the late layers (small feature maps, LeViT's 16-token last stage) on both BatchNorm models
- A high alpha (0.8 to 0.95) prevents the small-batch collapse at the cost of a smaller gain at large batches
- Updating every 5 batches keeps most of TENT's accuracy at close to plain-inference throughput
- The combined setting (high alpha, k around 5) beats plain TENT at small batches in both accuracy and throughput

Either outcome is a valid finding.

---

## 10. Analysis questions

**Overarching:** why are the metrics what they are? Every result in the Analysis section should come with an explanation of its cause, not just the number.

**Accuracy and stability**
1. How much accuracy does each method recover over no adaptation, and does that hold for every corruption, or only some (e.g. brightness vs. fog)?
2. At what batch size does TENT start to fail on each model?
3. Does LeViT-256 (a BatchNorm transformer) behave like MobileNetV2 (a BatchNorm CNN) or like EdgeNeXt (LayerNorm) at small batches? Why?
4a. If EdgeNeXt also degrades at small batches, why? Does its final LayerNorm show the confidence shortcut (scale and confidence rising without accuracy)?
4. Does Norm alone account for most of TENT's gain, and most of its failure?

**The modifications**
5. Does blending statistics prevent collapse at small batches? Which alpha works best at each batch size?
6. How much throughput does updating every k batches gain, and how much accuracy does it lose? Is there a sweet-spot k?
7. Do the two modifications combine well (high alpha + large k)? How much better is Modified TENT than plain TENT on each model, and does the same setting suit all of them?

**Cost**
8. How much does adaptation slow down prediction itself, compared to plain inference?
9. Could each method keep up with a real camera (10 to 30 frames per second) at the batch sizes tested? Note that batching itself adds delay: a 10 fps camera waits 1.6 s to fill a batch of 16.

**Failures and limits**
10. What kinds of images does adaptation get wrong that the original model got right?
11. Which BatchNorm layers' statistics break first at small batches, and is the pattern the same in LeViT and MobileNetV2?
12. What can't these results tell us? (Synthetic weather, desktop GPU timing, short image streams.)

**Bottom line**
13. If deploying on an edge camera, which method, alpha, k and batch size would we choose, and why?

---

## 11. Application framing

The project is a research analysis, framed around one deployment scenario so it reads as applied:

- **Scenario:** a roadside camera or delivery robot running a small classifier, processing a few frames at a time, when snow starts. Batch sizes become "frames per update"; throughput becomes "can it keep up with the camera".
- **Practical takeaway table** in the conclusion: which settings to use given the model type, batch size, and speed budget.
- **Optional streaming demo** (section 8).

## 12. References to cite (what we use)

A literature review isn't expected (guidelines §6); cite the papers, datasets, code and models used.

| Work | Used for |
| --- | --- |
| TENT (Wang et al., ICLR 2021) | The method studied |
| Schneider et al. (NeurIPS 2020), "Improving robustness against common corruptions by covariate shift adaptation" | Blending training and test BatchNorm statistics (Modification 1) |
| ImageNet-C (Hendrycks & Dietterich, ICLR 2019) | The corruption benchmark |
| LeViT (Graham et al., ICCV 2021) | Edge model |
| MobileNetV2 (Sandler et al., CVPR 2018) | Edge CNN |
| EdgeNeXt (Maaz et al., ECCV Workshops 2022) | Edge LayerNorm model (verify venue) |
| timm, PyTorch, the team's TENT code (machine-moon/tnt) | Code and pretrained weights |

Don't present the modifications as new methods: describe them as changes we test.

**Q&A only (not in the report):** if asked about newer TTA methods: "later methods stabilise TENT but add cost; we focused on how far TENT itself can be optimized cheaply."

Rule for new methods that come up: **not part of this project.**

---

## 13. Implementation plan

1. **Shared TENT harness** (already exists): data loading, timing and metrics shared by every method.
2. **Check correctness** before modifying anything (experiment 1).
3. **Add Norm** (a configuration of the harness: batch statistics on, no gradient step).
4. **Model setup:** LeViT-256: adapt the token BatchNorms, apply the head fix to `head` and `head_dist`, run the loss on the averaged logits. MobileNetV2 and EdgeNeXt: confirm norm types and that batch 1 runs. **Save each BatchNorm layer's training statistics before configuring the model for TENT** (the harness discards them), for blending, the head fix and experiment 7.
5. **Add the two modifications** (a few hours in total).
6. **Log every metric in every run** from the start: results to CSV, one config per run.

## 14. Team split

Each person owns their models through every experiment, using one shared script.

| Person | Owns |
| --- | --- |
| Member 1 | Shared harness, Norm, both modifications, Modified TENT selection (5c), MobileNetV2, cost measurements (experiment 4) |
| Member 2 | LeViT-256, including the head fix and the BatchNorm statistics analysis (experiment 7) |
| Member 3 | EdgeNeXt-Small (LayerNorm: no BatchNorm fixes, no blending), including the confidence-shortcut log, and the failure-case figure (experiment 6) |

Shared: failure cases, analysis, report. Everyone must be able to explain, in their own words, why BatchNorm breaks with small batches, what TENT does, and what each modification changes.

## 15. Timeline

| Dates | Goal |
| --- | --- |
| Nov 12 | Lock this plan. Confirm the research question with the instructor |
| Nov 12 to 13 | Download data, correctness check passes on all models |
| Nov 14 to 16 | Main comparison, batch size sweep, cost measurements |
| Nov 17 to 18 | Both modifications and their trade-off curves |
| **Nov 19** | **Experiments freeze.** BatchNorm statistics analysis done; demo only if everything else is done |
| Nov 20 to 24 | Analysis, figures, report |
| Nov 25 | README, code cleanup, final read, buffer |
| Nov 26 | Submit |

**Cut order if behind:** optional investigations (8A) → streaming demo → severity 3 → confidence-shortcut log → batch size 2 → alpha 0.5 → MobileNetV2 in experiment 7. Never cut experiments 1 to 6, or experiment 7 on LeViT.

## 16. Report structure (4 to 6 pages)

| Section | Content | Pages | Marks |
| --- | --- | --- | --- |
| 1. Problem and motivation | Problem, research question, scenario | 0.5 | 1 |
| 2. Method | TENT, Norm, the two modifications | 1 | 2 |
| 3. Implementation and data | ImageNet-C subsets, models, checkpoints, settings, head fix, correctness check (experiment 1), what's ours vs reused | 0.75 | 2 |
| 4. Experiments and results | Experiments 2 to 6, Tables 1 to 2, Figures 1 to 2 | 1.5 | 2 |
| 5. Analysis and discussion | Analysis questions, BatchNorm statistics analysis (Figure 4), failure cases (Figure 3), limitations | 1 to 1.5 | 2 |
| 6. Conclusion | Answer, takeaway table, lessons | 0.25 | 1 (with code) |

## 17. Limitations to state

- ImageNet-C is synthetic weather on photos, not real camera footage
- Timing on a desktop GPU is relative cost, not on-device latency
- Image streams are short compared to long-term deployment
- Pretrained checkpoints differ in training recipes across models
- Unless Option A (section 8A) is run, the LayerNorm conclusion rests on one model (EdgeNeXt)

## 18. Open items

- [ ] Pin the LeViT-256 timm checkpoint tag and confirm its head names (`head`, `head_dist`)
- [ ] Pin the MobileNetV2 and EdgeNeXt-Small timm tags; confirm EdgeNeXt has no BatchNorm and find its final norm layer
- [ ] Check in the TENT paper: learning rate, momentum and how the learning rate scales with batch size
- [ ] Confirm the research question with the instructor
- [ ] Confirm the dataset download from the Zenodo record
- [ ] AI-use rule: the work must be your own and explainable. Read and understand every line of code that goes in

---

## 19. Glossary

| Term | Meaning |
| --- | --- |
| Test-time adaptation (TTA) | Adjusting a trained model during deployment using the unlabelled images it receives |
| Batch / batch size | The group of images processed together / how many. Edge devices typically use small batches |
| Severity | ImageNet-C corruption strength, from 1 (mild) to 5 (strongest) |
| Normalization layer | A layer that rescales features to a standard range, then applies a learned scale and shift. TENT adapts only that scale and shift |
| BatchNorm | Normalizes using statistics (mean, variance) computed over the whole batch. Noisy when the batch is small |
| LayerNorm / GroupNorm | Normalize using statistics from each image on its own, so they don't depend on batch size |
| Training statistics | The mean and variance BatchNorm stored during training, used instead of batch statistics in normal inference |
| Norm (method) | Using test-batch statistics in BatchNorm without any gradient update |
| Blended statistics | A weighted mix (alpha) of training and test-batch statistics |
| Head fix | Keeping the BatchNorm layers in a model's classification head on training statistics, because they act on one vector per image and break at batch sizes of 1 or 2 |
| Entropy | How spread out a prediction is across classes. Low = confident, high = unsure. TENT minimizes it |
| Collapse | When adaptation drives the model to predict the same few classes for everything |
| Forward / backward pass | Forward: computing the prediction. Backward: computing gradients for the update. Only adaptation needs the backward pass |
| Top-1 accuracy | Percentage of images whose highest-scoring class is correct |
| Plain inference time | Time per image for the unadapted model with no gradients |
| Prediction latency | Time per image until the adapted model gives its answer |
| Throughput | Images per second including the update; decides whether a device can keep up with a camera |
| Peak GPU memory | The highest memory use reached during one adaptation step |
| ECE (expected calibration error) | How far the model's confidence is from its actual accuracy |
| Edge device | A small, low-power device running the model itself, such as a camera, robot, phone or Jetson board |
| alpha | In Modification 1, the weight on training statistics (0 = batch only, 1 = training only) |
| k | In Modification 2, the update runs on 1 batch in every k |
