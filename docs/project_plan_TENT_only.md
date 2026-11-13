# COMP 4102 Final Project: How TENT Behaves on Newer Architectures

Test-time adaptation under weather corruption on architectures TENT was not evaluated on (ConvNeXt-Tiny, LeViT-256, ViT-B/16), with ResNet-50 as the baseline.
Due **Nov 26, 2026**. Report 4 to 6 pages (excluding references). Possible Q&A Dec 2 to 11.
Compute: 2 GPUs, 8 GB each, on the university VM (RTX 3060 Ti; confirm the second card with `nvidia-smi -L`).
Results and findings so far are logged in [findings.md](findings.md); add every new result there.

Items marked **(verify)** must be checked against the source before they go in the report.

This version replaces "Optimizing TENT for Edge Devices". What changed:
- **The research question** is now about how TENT behaves on **architectures it wasn't tested on**.
- **TENT is studied as published, with no modifications.** The group decided against modifying it because of the issues that could arise. Blended statistics, update-every-k and Modified TENT are removed.
- **Models:** ResNet-50 is the baseline; ConvNeXt-Tiny, LeViT-256 and ViT-B/16 are the newer architectures. MobileNetV2 and EdgeNeXt are dropped.

The title above is a proposal.

---

## 1. Problem

Image classifiers lose accuracy when conditions change, for example in snow or fog, and usually can't be retrained after deployment. Test-time adaptation (TTA) adjusts the model using the unlabelled images it receives. TENT (Wang et al., ICLR 2021) is the classic method:
- it recomputes BatchNorm statistics from each test batch;
- it updates the normalization layers' scale and shift by minimizing prediction entropy.

TENT's ImageNet-C results were all on **ResNet-50**, a convolutional network where every BatchNorm normalizes 2D feature maps. Its only attention-based model was a small network on CIFAR-100-C (SAN-10, **verify**). Newer architectures use normalization in ways TENT was never tested on:
- BatchNorm on token sequences inside attention (LeViT);
- BatchNorm after pooling in the classifier heads (LeViT);
- LayerNorm in a modernized CNN (ConvNeXt);
- LayerNorm in a pure transformer (ViT).

This project tests whether TENT's behaviour carries over to these architectures, and finds where and why it differs.

## 2. Research question

**How does TENT behave on newer architectures it was not evaluated on (ConvNeXt-Tiny, LeViT-256 and ViT-B/16), and what causes the differences from its behaviour on ResNet-50?**

Sub-questions:

1. **Does it carry over?** At batch 64 and at small batches, does TENT improve on no adaptation (and on Norm, for BatchNorm models) for the newer models as it does for ResNet-50?
2. **What does the work, the statistics or the update?** How much of TENT's gain, and of its failures, comes from the test-batch statistics alone (Norm) versus the entropy gradient step? On the LayerNorm models, where only the update exists, does TENT still help?
3. **Which mechanisms cause the differences?** Which of the architectural mechanisms in section 4A explain what we observe: BatchNorm on tokens, BatchNorm after pooling, LayerNorm instead of BatchNorm, the final norm before the classifier, small batches?
4. **How sensitive is it?** How do batch size, learning rate and corruption type change TENT's behaviour on each architecture?

Course fit (guidelines §2): "reproduce part of an existing paper or method and investigate its behaviour". The guidelines also say that when relying on an existing method you must "evaluate it, compare it, … study failure cases, vary important parameters, or test it systematically". The investigation experiments (E6–E12) are what do that, so they're core, not optional.

## 3. Scope

| In scope | Out of scope |
| --- | --- |
| Image classification (1,000 ImageNet classes) | Detection, segmentation |
| ImageNet-C weather corruptions (synthetic) | Real camera or driving footage |
| Pretrained models, no retraining | Training or fine-tuning models |
| TENT as published, plus Norm and no adaptation as baselines | Modifying TENT; other TTA methods (SAR, EATA, CoTTA): discussed in one or two sentences, not run |
| Relative cost on a desktop GPU | Timing on real edge hardware |

---

## 4. Models

| Model | Year | Normalization | Role | Size (approx., verify) | timm tag (pin it) |
| --- | --- | --- | --- | --- | --- |
| **ResNet-50** | 2016 (CVPR) | BatchNorm, CNN | **Baseline.** TENT's own ImageNet-C model. It shows our setup reproduces TENT's behaviour, so differences on the other models can be attributed to architecture | 25.6M params | `resnet50.tv_in1k` (torchvision's original weights; **verify** this is what TENT's code loads) |
| **ConvNeXt-Tiny** | 2022 (CVPR) | LayerNorm, CNN | **Newer CNN.** A modernized ResNet that swaps BatchNorm for LayerNorm | 28.6M params | `convnext_tiny.fb_in1k` (ImageNet-1k only, to match ResNet-50; **verify**) |
| **LeViT-256** | 2021 (ICCV) | BatchNorm, transformer (64 layers) | **Newer transformer with BatchNorm.** Uses BatchNorm in ways TENT never saw | 18.9M params | `levit_256.fb_dist_in1k` |
| **ViT-B/16** | 2021 (ICLR) | LayerNorm, transformer | **Newer transformer with LayerNorm.** No batch statistics; TENT keeps only its scale-and-shift update | 86M params | `vit_base_patch16_224.orig_in21k_ft_in1k` (the repo's current config; ImageNet-21k pretraining, then 1k, **verify**) |

**How the models fit together.** The four models form a 2×2 grid, with ResNet-50 as the baseline corner:

| | BatchNorm | LayerNorm |
| --- | --- | --- |
| **CNN** | ResNet-50 (baseline, TENT's paper) | ConvNeXt-Tiny |
| **Transformer** | LeViT-256 | ViT-B/16 |

Each pair isolates one factor:

| Comparison | Held fixed | Changed | What a difference points to |
| --- | --- | --- | --- |
| ResNet-50 vs ConvNeXt | CNN family, similar size | BatchNorm → LayerNorm (plus ConvNeXt's modernized design) | Normalization type in a CNN |
| ResNet-50 vs LeViT | BatchNorm | CNN → transformer | How BatchNorm is used inside a transformer |
| LeViT vs ViT-B | Transformer | BatchNorm → LayerNorm | Normalization type in a transformer |
| ConvNeXt vs ViT-B | LayerNorm | CNN → transformer | Architecture, with no batch statistics involved |

If both LayerNorm models behave alike and differently from both BatchNorm models, the cause is the normalization type. If both transformers behave alike and differently from both CNNs, it's the architecture.

**ResNet-50 specifics**
- BatchNorm after every convolution, on 2D feature maps. The last stage's maps are 7×7, so at batch 1 each channel has 49 values.
- No BatchNorm after pooling, so no head fix is needed.

**ConvNeXt-Tiny specifics**
- LayerNorm (timm `LayerNorm2d`) inside every block and between stages, normalizing each position over its channels. `LayerNorm2d` is a subclass of `nn.LayerNorm`, so TENT already adapts it.
- A final LayerNorm in the classifier head (`head.norm`), right before the linear layer: the confidence-shortcut location (M4). Logged with `experiment.track_norm: head.norm`.
- LayerScale parameters in each block (a learned per-channel scale). TENT doesn't adapt them, because they aren't normalization layers; note it in the method section.

**LeViT-256 specifics**
- BatchNorm after every linear layer, including the q/k/v projections inside attention (`Linear` + `BatchNorm1d`). 64 BatchNorm layers in total, counted by type.
- **Token BatchNorms** see `[batch × tokens, channels]`, so they still have many values per channel at batch 1 (196 → 49 → 16 tokens across the three stages).
- **Two heads** (`head` and `head_dist`, from distillation training), averaged at test time. TENT's loss runs on the averaged logits.
- **Head fix (used only at batch 1):** each head is `BatchNorm1d(512)` + `Linear` on the pooled vector. At batch 1 in adaptation mode TENT crashes ("Expected more than 1 value per channel when training"). The head fix keeps both head BatchNorms on their training statistics and doesn't adapt them. It's **off by default**, so every run is TENT as published, and it's turned on only for LeViT's batch-1 runs, where TENT can't run without it. E10 turns it on at batch 2, 4, 16 and 64 to measure what it changes. (It does change results: at batch 64, TENT on fog gets 1.3% with it and 26.7% without it, so it must not be applied where TENT can run without it.)

**ViT-B/16 specifics**
- 86M parameters: the heaviest model, about 3× ConvNeXt-Tiny's compute. TENT's backward pass at batch 64 needs mixed precision to fit in 8 GB; the config has `amp: true`. Check memory in E1, and give it its own GPU.
- Pre-norm LayerNorm before attention and before the MLP in every block, plus a final `norm` before the classifier (M4). Logged with `experiment.track_norm: norm`.
- ImageNet-21k pretraining differs from the other three (all ImageNet-1k); state it as a limitation.

### 4A. Mechanisms TENT's paper did not account for

TENT's ImageNet-C results only covered ResNet-50, where every BatchNorm normalizes convolutional feature maps. These mechanisms are new on the other models. Each one maps to experiments.

| ID | Mechanism | Model | Why it might change TENT's behaviour | Tested by |
| --- | --- | --- | --- | --- |
| M1 | **BatchNorm on token sequences**, after every linear layer including q/k/v | LeViT | Statistics are pooled over batch × tokens, not spatial maps. Scaling the q and k BatchNorms rescales the attention logits. BatchNorm everywhere means TENT's update touches every layer | E1–E3, E7, E8, E9, Option A |
| M2 | **BatchNorm after global pooling** (one value per image) | LeViT heads | Crashes at batch 1 and gives ±1 features at batch 2. ResNet-50 has no such layer | E10 |
| M3 | **LayerNorm instead of BatchNorm**: no batch statistics | ConvNeXt, ViT-B | TENT's gain from test-batch statistics disappears; only the scale-and-shift update is left. Expected to be less sensitive to batch size | E2, E3 (ConvNeXt vs ResNet-50, ViT-B vs LeViT) |
| M4 | **A final norm right before the classifier** | ConvNeXt (`head.norm`), ViT-B (`norm`) | TENT can lower entropy by inflating that layer's scale, sharpening logits without better features | E6 (scale log), E11 |
| M5 | **Two averaged classifier heads** | LeViT | TENT's loss is on the averaged logits, a setup the paper never considered | Method section note only |
| M6 | **Small batches** | All | TENT's ImageNet results used one batch size (**verify** which). Later work (SAR) reports TENT failing at batch 1 | E3 |

---

## 5. Dataset

- **ImageNet-C, weather subset only:** snow, frost, fog, brightness (`weather.tar`, [Zenodo record 2235448](https://zenodo.org/records/2235448)). It's on the VM at `data/ImageNet-C/`, with all four corruptions complete at severity 5 (1,000 classes and 50,000 images each).
- **Severity 5** as the main setting. Other severities only for E12, if they're on disk.
- **Test subset:** a seeded shuffle (`runtime.seed=0`), first 10,000 images per corruption, the same images in the same order for every model and method.
- **Check slice (E1):** the first 2,048 images of the same order.
- ImageNet-C is built from the ImageNet validation set, so the pretrained models never saw these images.

## 6. Methods

| Method | What it does | Role |
| --- | --- | --- |
| No adaptation | Pretrained model, unchanged | Starting point: how much the weather costs |
| Norm | BatchNorm uses each test batch's statistics; no gradient updates | Isolates the effect of the statistics alone. BatchNorm models only. It's the first half of TENT, so it's an ablation of TENT, not a separate method |
| **TENT (ICLR 2021)** | Norm + one SGD step per batch on the normalization layers' scale and shift, minimizing prediction entropy | **The method studied, as published** |

**On the LayerNorm models (ConvNeXt, ViT-B):** there are no batch statistics, so Norm is the same as no adaptation, and TENT is only the scale-and-shift update.

### TENT in one update

```python
# per test batch x
out = model(x)                      # forward pass (this is the prediction); BN uses batch statistics
loss = entropy(softmax(out)).mean() # how unsure the model is, averaged over the batch
loss.backward()
opt.step(); opt.zero_grad()         # one SGD step on the norm layers' scale and shift
return out
```

**Settings:** TENT's published optimizer, SGD with momentum 0.9 and lr 0.00025 at batch 64, scaled linearly with batch size (**verify** against TENT's paper and code). One step per batch. The model resets to its pretrained weights before each corruption. ViT-B uses lr 0.001 in the current config (**verify**). E8 varies the learning rate to measure sensitivity; that's a setting of TENT, not a modification.

---

## 7. Metrics

**Primary: raw**
- Entropy (TENT's loss) per model and corruption - how uncertain the model's predictions are on average; it's the quantity TENT minimizes, so it shows whether TENT is doing what it's designed to do
- Entropy per image over the stream - how that uncertainty changes as TENT adapts; a steady drop means it's working, a rise toward the maximum (ln 1000 ≈ 6.9) means it's breaking down

**Primary: results, per model**
- Top-1 accuracy (and error) - share of images whose top prediction is correct; the headline number, comparable with TENT's paper and ImageNet-C results
- Macro precision - for each class, how often a prediction of that class is correct, averaged over classes; drops sharply when a model collapses onto a few classes
- Macro recall - for each class, how many of its images are found, averaged over classes; close to accuracy here, since the test subset has roughly 10 images per class
- Macro F1 - the harmonic mean of precision and recall per class, averaged; one number that penalizes both missed classes and over-predicted ones
- Gain over no adaptation - TENT's accuracy minus the unadapted model's; whether TENT helps at all on that model and corruption
- Gain over Norm - TENT's accuracy minus Norm's (BatchNorm models only); how much TENT's gradient update adds beyond recomputing BatchNorm statistics
- Accuracy over the stream - accuracy per 256-image chunk; shows when a failure starts and whether TENT improves or degrades over time
- Collapse rate - share of predictions going to the single most common class. Healthy is about 1% or less; near 100% means the model predicts one class for everything. It catches a collapse that accuracy alone can't tell apart from a uniformly worse model. Read it with entropy: a model that's failing by becoming uncertain can still have a low collapse rate
- Mean confidence - average probability of the top class; compared with accuracy, it shows whether the model is getting more confident without getting more correct

**Primary: model size**
- Total parameters - how big each model is; context for comparing models of different sizes
- Adapted parameters and their share of the total - how much of the model TENT changes; a small share means a cheap, contained update
- Number of normalization layers - how many places TENT can adapt, and of which type (BatchNorm or LayerNorm); part of explaining why models react differently
- Parameter memory (MB) - storage the model needs; relevant to whether it fits on a small device

**Secondary: inference speed and latency**
- Plain inference time per batch and per image
- Prediction latency under TENT (forward pass only)
- Full adaptation time per batch (forward + backward + step)
- Time split: forward, loss, backward, step
- 95th-percentile adaptation time
- Throughput, plain and with adaptation (images per second)
- Peak GPU memory, plain and with adaptation
- Memory split: activations, parameters, optimizer state

**Diagnostic (for the mechanisms)**
- Final-norm scale over the stream (LayerNorm models)
- Gradient norm per update (new code)
- Per-layer BatchNorm shift and noise (BatchNorm models)
- Per-layer change in scale and shift by the end of the stream (optional, new code)

**Timing rules:** synchronize before stopping each timer, skip warm-up batches, report the median, use the same GPU for every method in a comparison.

---

## 8. Experiments

Fixed for every run unless stated otherwise: ImageNet-C weather, severity 5, the seeded 10,000-image test subset, pretrained ImageNet weights, TENT's published settings (section 6).

Experiment numbers match the IDs in `scripts/plan.py`. Number 5 is unused: it held the modification experiments, now removed.

| # | Experiment | Models | Output | Code status | Priority |
| --- | --- | --- | --- | --- | --- |
| 1 | **Correctness check:** batch 64, 2,048-image slice. TENT (and Norm, on BatchNorm models) should beat no adaptation on snow, frost and fog. Also a manual comparison with the official TENT code on a few batches | All | One paragraph | Done for LeViT. Needs ResNet-50, ConvNeXt, ViT-B | Core, first |
| 2 | **Main comparison** at batch 64: no adaptation / Norm / TENT, with every primary metric | All | Table 1 | Done for LeViT | Core |
| 3 | **Batch-size sweep:** Norm / TENT at batch 1, 2, 4, 16, 64 | All | Figure 1: accuracy vs batch size, one panel per model (2×2, matching the model grid) | Running for LeViT | Core, headline |
| 4 | **Cost:** plain inference vs TENT; time split, latency, throughput, memory | All | Table 2 | Ready | Core |
| 6 | **Failure cases:** accuracy and entropy over the stream, images TENT got wrong that the original got right, collapse rate, per-class precision; the final-norm scale log on ConvNeXt and ViT-B | All | Figure 3 | Predictions already saved per run | Core |
| 7 | **BatchNorm statistics by layer:** shift (training vs test) and noise (batch vs test) at batch 1, 4, 16, 64, by stage, all four corruptions. Compare fog with the other three, and LeViT with ResNet-50 | ResNet-50, LeViT | Figure 4 | Ready (`bnstats`) | Core |
| 8 | **Learning-rate sensitivity:** TENT at lr 1e-5, 2.5e-5, 1e-4, 2.5e-4, 1e-3, batch 64 | All | Figure 5: accuracy vs lr, one line per corruption, Norm dashed | Ready (`plan.py --only E8`) | Core |
| 9 | **Gradient size per update:** the norm of TENT's gradient and of each parameter change, every update, all four corruptions (fog compared with the other three) | ResNet-50, LeViT (ConvNeXt and ViT-B if time) | Explains failures together with E7 | Ready (`experiment.log_gradients`) | Core |
| 10 | **Head-fix ablation:** Norm and TENT on LeViT with the head fix **on** at batch 2, 4, 16 and 64, compared with E3 (TENT as published, head fix off). Batch 1 has nothing to compare: TENT can't run there without the fix | LeViT | One line in Table 1 or the text (M2) | Ready | Core (cheap) |
| 11 | **Confidence-shortcut test:** TENT with the final norm frozen vs plain TENT, at batch 1, 4, 16 | ConvNeXt, ViT-B | M4: does freezing it stop entropy falling without accuracy gain, and is the effect the same in a CNN and a transformer? This is a diagnostic ablation; the main results use plain TENT | Ready (`plan.py --only E11` on the LayerNorm models) | Core (cheap) |
| 12 | **Severity sweep on fog:** severities 1–5 | ResNet-50, LeViT | At what shift strength failures start | Ready, if the other severities are on disk | Optional |
| 13 | **Seed repeats:** E2 with seeds 1 and 2 | All | Error bars on Table 1; backs the "within noise" threshold | Ready | Optional (recommended) |

**Which models run which experiments**

| Experiment | ResNet-50 | ConvNeXt-Tiny | LeViT-256 | ViT-B/16 |
| --- | --- | --- | --- | --- |
| 1–4 | ✓ | ✓ (no Norm) | ✓ | ✓ (no Norm) |
| 6. Failure cases | ✓ (reference) | ✓ (final-norm log) | ✓ | ✓ (final-norm log) |
| 7. BatchNorm statistics | ✓ | – | ✓ | – |
| 8. Learning rate | ✓ | ✓ | ✓ | ✓ |
| 9. Gradient size | ✓ | if time | ✓ | if time |
| 10. Head-fix ablation | – | – | ✓ | – |
| 11. Confidence shortcut | – | ✓ | – | ✓ |
| 12. Severity sweep | ✓ | – | ✓ | – |
| 13. Seeds | ✓ | ✓ | ✓ | ✓ |

**Order:**
1. E1 on every model.
2. E2 and E3.
3. E4, E6 (from the saved predictions), E7, E8, E10, E11.
4. E9.
5. E12 and E13 if time allows.

**GPU split:** ViT-B on one GPU throughout. ResNet-50, ConvNeXt and LeViT share the other.

### 8A. Optional investigations (only after the core experiments)

**Option A: which layers matter.** These are diagnostic ablations, not changes to the method studied. Already supported in the code (`trainable_prefixes`, `frozen_prefixes`, `bn_source_prefixes`).
- **Stage swap on LeViT and ResNet-50:** Norm at batch 1, with one stage at a time on training statistics. It shows which stage's noisy statistics hurt most, and whether that's the same in a CNN and a transformer.
- **Which layers TENT adapts:** all / all but the last stage / last stage only / first stage only. Measure accuracy, backward time and memory. On ConvNeXt vs ViT-B, this also compares where LayerNorm sits.
- The attention-BatchNorm freeze from the fog investigation (`findings.md`) belongs here.

**Option B: streaming demo.** A sequence switching from clean to fog, plotting running accuracy for no adaptation and TENT.

---

## 9. Preliminary findings (2026-11-11; details in findings.md)

| Finding | Evidence |
| --- | --- |
| TENT **collapses on LeViT fog, even at batch 64**: accuracy goes to 0 within about 8 updates, and entropy *rises* toward uniform | E1 (94.5% error), E2 on 10,000 images (98.7%) |
| It isn't a code bug | TENT with a near-zero learning rate reproduces Norm exactly |
| No learning rate makes TENT beat Norm on LeViT fog | lr 1e-5 and 2.5e-5 are stable but worse than Norm; 5e-5 degrades over the stream |
| Freezing LeViT's 16 attention BatchNorms doesn't prevent the collapse | 89.9% error |
| On LeViT's other corruptions, TENT ≈ Norm | E2: within 0.7 points |
| On LeViT, Norm alone gives most of the gain over no adaptation | E2: Norm 45.5% vs no adaptation 49.9% mean error |

`findings.md` also records exploratory blended-statistics runs from before the decision not to modify TENT. They aren't part of this plan.

ResNet-50 hasn't been run yet; it's what shows whether the collapse is specific to LeViT.

## 10. Hypotheses

- On **ResNet-50**, TENT is stable at batch 64 on every corruption, and clearly better than Norm, consistent with TENT's paper.
- On **LeViT**, the entropy update is unstable (fog) or adds little (other corruptions); most of the gain comes from the statistics. Its stable learning-rate range is much narrower than ResNet-50's (E8).
- **Fog** shrinks feature variance more than the other corruptions, so gradients through BatchNorm are larger on fog (E7, E9).
- On the **LayerNorm models (ConvNeXt, ViT-B)**, TENT's gain at batch 64 is smaller than on ResNet-50 (no statistics to adapt), but they degrade less at small batches (no batch statistics to go noisy).
- **ConvNeXt behaves more like ViT-B than like ResNet-50** under TENT, i.e. normalization type matters more than CNN vs transformer.
- On **ConvNeXt and ViT-B**, TENT raises the final norm's scale and the confidence faster than accuracy (the confidence shortcut), and freezing that layer reduces it (E11).
- The head fix changes TENT's results on **LeViT** even where TENT can run without it (E10).
- On the **BatchNorm models**, TENT fails at small batches (batch 1–2), and Norm fails there too, so the failure starts in the statistics.

Either outcome of each is a valid finding.

---

## 11. Analysis questions

**Overarching:** for every result, explain *why*, not only *what*.

**Does TENT carry over?**
1. Does TENT reproduce its expected behaviour on ResNet-50 in our setup?
2. How do the three newer models differ from ResNet-50: in gain at batch 64, in stability, and in the batch size where they break?
3. In the 2×2 grid, which factor explains the differences better: normalization type (BatchNorm vs LayerNorm) or architecture (CNN vs transformer)?

**What does the work?**
4. On each BatchNorm model, how much of TENT's gain comes from the statistics (Norm) and how much from the update (TENT − Norm)?
5. On the LayerNorm models, where only the update exists, does TENT help at all, and is the gain real or a confidence shortcut?
6. Why does the update help ResNet-50 (if it does) but not LeViT?
7. Does lower entropy go with higher accuracy on every model, or can entropy fall while accuracy doesn't?

**Mechanisms (section 4A)**
8. Why does LeViT collapse on fog in particular (E7, E9, E12)?
9. What does the head fix change, and why does it make the fog collapse worse (E10)?
10. Does the final norm's scale rise without accuracy on ConvNeXt and ViT-B, and does freezing it help (E6, E11)? Is it the same in the CNN and the transformer?
11. How sensitive is each model to TENT's learning rate, and does that follow the normalization type (E8)?

**Failures and cost**
12. What kinds of images does TENT get wrong that the original model got right, and are the failures confident or uncertain (E6)?
13. What does TENT cost relative to plain inference on each model, and is its gain over Norm worth that cost (E4)?

**Limits**
14. What can't these results tell us? (Synthetic weather, one seed unless E13 runs, short streams, four models, ViT-B's different pretraining, desktop GPU timing.)

**Bottom line**
15. When deploying TENT on a newer architecture, what should a practitioner check first?

---

## 12. References to cite (what we use)

A literature review isn't expected (guidelines §6). Cite the papers, datasets, code and models used.

| Work | Used for |
| --- | --- |
| TENT (Wang et al., ICLR 2021) | The method studied. Also its evaluated models (ResNet-26/50, SAN-10, MDEQ, HRNet-W18; **verify**) |
| ImageNet-C (Hendrycks & Dietterich, ICLR 2019) | The benchmark |
| ResNet (He et al., CVPR 2016) | Baseline model |
| ConvNeXt (Liu et al., CVPR 2022) | Newer CNN |
| LeViT (Graham et al., ICCV 2021) | Newer transformer with BatchNorm |
| ViT (Dosovitskiy et al., ICLR 2021) | Newer transformer with LayerNorm |
| SAR (Niu et al., ICLR 2023), EATA (Niu et al., ICML 2022) | One or two sentences in the discussion only (**verify** details) |
| timm, PyTorch, the team's TENT code (machine-moon/tnt) | Code and pretrained weights |

**On newer TTA methods (report and Q&A):**
- **Report:** *"Later methods such as EATA and SAR extend TENT with safeguards that make it more stable. We study TENT itself, because it is a standard baseline that these methods build on, and a minimal method lets us attribute behaviour to its mechanism."*
- **Q&A:** SAR adds filtering, sharpness-aware updates and resets at about twice TENT's cost per update. Its reset rule targets confident collapse, while our fog collapse went toward uncertainty. Testing whether SAR's safeguards prevent the failures we find is future work.
- **If asked why we don't modify TENT:** we chose to study the published method so that every behaviour we report can be attributed to TENT itself, not to our changes.

---

## 13. Implementation status

In the `ashwin-LeVIT` branch (2026-11-12):

| Item | Status |
| --- | --- |
| Harness, Norm, TENT, head fix, per-image predictions, final-norm probe, cost profiler, BatchNorm statistics | Done (`src/tnt_pytorch/`) |
| Modifications (blending, update every k, Modified TENT) and E5A–E5C | Removed |
| `plan.py` IDs for E1–E4, E6–E13 and A | Done |
| E9 gradient-norm logging (`experiment.log_gradients`, via optimizer hooks; `Tent` unchanged) | Done |
| Macro precision, recall and F1; model-size table; tables for E8–E13 | Done (`analysis/summarize.py`, from saved predictions) |
| Figures: Figure 1, stream (E6), BatchNorm statistics (E7), learning rate (E8), gradient size (E9) | Done (`analysis/plots.py`) |
| LeViT config | Done |
| ResNet-50 and ConvNeXt-Tiny configs and `plan.py` entries; ViT-B config check | Teammates' branches (ConvNeXt `track_norm: head.norm`) |
| 2×2 panel layout for Figure 1 | To do once all four models have results |
| `matplotlib` in `pyproject.toml` | Not added (the lock update needs download.pytorch.org). Use `uv run --no-sync --with matplotlib …` |

## 14. Team split

Three people, four models. Each person owns their models through every experiment, using the shared scripts.

| Person | Owns |
| --- | --- |
| Member 1 | LeViT-256: every experiment that applies, including the fog investigation (E7, E9, E12) and the head-fix ablation (E10) |
| Member 2 | ViT-B/16 and ConvNeXt-Tiny (the LayerNorm models): E1–E4, E6, E8, E11 (confidence shortcut on both) |
| Member 3 | ResNet-50 (baseline): E1–E4, E6–E9, E12. Also the summary tables and figures |

Shared: findings.md, analysis, report. Everyone must be able to explain, in their own words:
- what TENT does;
- why BatchNorm breaks at small batches, and why LayerNorm doesn't;
- what Norm isolates;
- why LeViT's fog result isn't a code bug.

## 15. Timeline

| Dates | Goal |
| --- | --- |
| Nov 12 | Lock this plan. Add ResNet-50 and ConvNeXt to `plan.py`, ViT-B to core, remove E5. Confirm the research question with the instructor |
| Nov 12 to 13 | E1 on ResNet-50, ConvNeXt and ViT-B. E3 on LeViT (running) |
| Nov 14 to 16 | E2, E3 on all models. E7, E8, E10, E11 |
| Nov 17 to 18 | E4, E9; E12 and E13 if time allows |
| **Nov 19** | **Experiments freeze** |
| Nov 20 to 24 | Analysis, figures, report |
| Nov 25 | README, code cleanup, final read, buffer |
| Nov 26 | Submit |

**Cut order if behind:** optional investigations (8A) → E13 → E12 → E9 on the LayerNorm models → batch 2 in E3. Never cut E1–E3 on all four models, E6, E7 on LeViT, or E8.

## 16. Report structure (4 to 6 pages)

| Section | Content | Pages | Marks |
| --- | --- | --- | --- |
| 1. Problem and motivation | TENT on architectures it wasn't evaluated on; research question; the 2×2 model grid | 0.5 | 1 |
| 2. Method | TENT, Norm, the mechanisms table (4A) | 0.75 | 2 |
| 3. Implementation and data | Models, checkpoints, subsets, settings, head fix, correctness check | 0.75 | 2 |
| 4. Experiments and results | Tables 1–2, Figures 1, 5 | 1.5 | 2 |
| 5. Analysis and discussion | Statistics vs update; normalization vs architecture; mechanisms (E7–E11); failure cases (Figures 3, 4); limitations | 1.5 | 2 |
| 6. Conclusion | Answer, practitioner checklist, lessons | 0.25 | 1 (with code) |

The analysis section gets more space than before: without modifications, the investigation carries the technical-work and analysis marks.

## 17. Limitations to state

- ImageNet-C is synthetic weather, not real camera footage
- One seed unless E13 runs; differences under about 0.5 points are likely within noise
- Four models, one per cell of the grid: conclusions are about these architectures, not about "transformers" or "LayerNorm models" in general
- ConvNeXt differs from ResNet-50 in more than normalization (kernel size, LayerScale, training recipe), so the ResNet-50 vs ConvNeXt comparison isn't a pure normalization swap
- Pretraining differs across checkpoints (ViT-B uses ImageNet-21k; LeViT uses distillation)
- We study TENT as published; we don't test fixes for the failures we find
- Timing on a desktop GPU is relative cost, not on-device latency
- Short image streams; one reset per corruption

## 18. Open items

- [ ] Agree on the new title and research question as a group; confirm with the instructor
- [ ] Pin the ResNet-50 tag and check TENT's code for which weights it uses
- [ ] Pin the ConvNeXt-Tiny tag (ImageNet-1k weights) and confirm its final norm is `head.norm`
- [ ] Confirm the ViT-B tag and that TENT at batch 64 fits in 8 GB with AMP
- [ ] Check TENT's paper for the learning rate, momentum and batch-size scaling, and which batch size its ImageNet results use
- [ ] Check TENT's paper for the models it evaluated (SAN-10, MDEQ) and their references
- [ ] Check whether ImageNet-C fog severities 1–4 are on the VM (for E12)
- [ ] Manual comparison with the official TENT code on a few batches (E1)
- [ ] Delete or move `outputs/levit_dbg_*`, the MobileNetV2 runs and any E5A runs before the final summary
- [ ] AI-use rule: the work must be your own and explainable. Read and understand every line of code that goes in

---

## 19. Glossary

| Term | Meaning |
| --- | --- |
| Test-time adaptation (TTA) | Adjusting a trained model during deployment using the unlabelled images it receives |
| Batch / batch size | The group of images processed together / how many |
| Severity | ImageNet-C corruption strength, from 1 (mild) to 5 (strongest) |
| Normalization layer | A layer that rescales features to a standard range, then applies a learned scale and shift. TENT adapts only that scale and shift |
| BatchNorm | Normalizes using the mean and variance computed over the batch. Noisy when the batch is small |
| LayerNorm | Normalizes each image (or token, or position) by its own statistics, so it doesn't depend on batch size |
| Training statistics | The mean and variance BatchNorm stored during training |
| Norm (method) | BatchNorm with test-batch statistics, no gradient update: the first half of TENT |
| Head fix | Keeping BatchNorm layers that see one value per image on training statistics, so TENT can run at batch 1. Off by default; used only where TENT can't run without it |
| LayerScale | A learned per-channel scale at the end of each ConvNeXt block. Not a normalization layer, so TENT doesn't adapt it |
| Entropy | How spread out a prediction is across classes. Low = confident, high = unsure. TENT minimizes it |
| Collapse | Adaptation driving the model to wrong predictions for everything: either onto a few classes (confident) or toward uniform (uncertain) |
| Collapse rate | Share of predictions going to the single most common class |
| Confidence shortcut | TENT lowering entropy by scaling up the final norm layer, making predictions sharper without making them more correct |
| Macro precision / recall / F1 | Per-class precision, recall and F1, averaged over the 1,000 classes |
