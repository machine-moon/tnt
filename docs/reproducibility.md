# Reproducibility record

This file records the concrete environment, data, weights, and commands used for the
weather study. The current headline numbers come from the TPU v4 study
(tarek-experiments); the earlier single-GPU sections below are kept as the pilot record.

## Environment

| Item | Value |
| --- | --- |
| Date | November 2026 |
| GPU | NVIDIA GeForce GTX 1080, 8 GB |
| Driver / CUDA | 550.142 / 12.4 |
| Python | 3.13 (pinned by `.python-version`) |
| PyTorch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| timm | 1.0.31 |
| safetensors | 0.8.0 |
| Environment manager | `uv` with `uv.lock` |

Torch reports `sm_50, sm_60, sm_70, sm_75, sm_80, sm_86, sm_90`; the GTX 1080 is
`sm_61`. A CUDA matmul smoke test succeeds through forward compatibility, but this is a
legacy compute capability and not a performance target.

## Data

| Item | Value |
| --- | --- |
| Archive | `weather.tar` from ImageNet-C (Zenodo record 2235448) |
| Archive MD5 | `33ffea4db4d93fe4a428c40a6ce0c25d` |
| Corruptions | snow, frost, fog, brightness |
| Severities | 1--5 |
| Images per cell | 50,000 |
| Main-tier subset | 1,000 per cell, evenly spaced in sorted order |
| Cache | uint8 npy for a 5,000-image superset, 14 GiB, outside the git working tree |

The cache stores five severity blocks per corruption in one array and a shared label
array. `ImageNetC` reads it with `np.load(..., mmap_mode="r")`; the model-specific
resize/crop and normalization are applied in the transform.

## Frozen weights

| Model | Source | SHA-256 |
| --- | --- | --- |
| ResNet-50 | torchvision `IMAGENET1K_V1` | `5d061a3c593d795bfe682d9b152bafbcf550579873492def3515b46db1189888` |
| ConvNeXt-Large | timm `convnext_large.fb_in22k_ft_in1k_384` | `d2d9196af67de8731710f67cfe0f6edcb4ce47986c29af3544d24f327e167b43` |
| ResNet-RS-420 | timm `resnetrs420.tf_in1k` | `ec261488011b30c5916de7c84e38ae3a0c227762ac7b01d33024d834c614665f` |

The JSON sidecars in `weights/` record parameter counts and creation metadata. The
safetensors files themselves are gitignored.

## Seeds and protocol

- Seeds: `46`, `2004`, `1867`.
- The seed controls model construction, NumPy/Python/PyTorch RNGs, and the order of the
  fixed evaluation subset.
- TENT: batch size 16 (ResNet-50, ConvNeXt-Large) or 8 (ResNet-RS-420), SGD momentum 0.9,
  weight decay 0, one epoch per cell.
- Learning rates: `2.5e-4` for ResNet-50 and ConvNeXt-Large; `4e-3` for ResNet-RS-420,
  selected on frost severity 5 seed 46 and then fixed.
- Evaluation resolution: 224×224 for all models. ConvNeXt-Large weights were trained at
  384×384 and ResNet-RS-420 at 320×320; the lower resolution is a throughput trade-off.
- Normalization baseline: target batch statistics, no affine optimization.
- Determinism: `torch.use_deterministic_algorithms(True)` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Data-loader workers: 0. The host has 64 MiB `/dev/shm`; two prefetched 224×224 batches
  exceed it and workers die with a bus error. The packed npy cache keeps single-process
  loading fast.

## Commands

```bash
uv sync
uv run python scripts/build_cache.py --source data --output /tmp/opencode/imagenet-c-weather-npy --examples 5000
TIER=main SEEDS="46 2004 1867" scripts/run_experiments.sh
uv run python scripts/aggregate.py --runs runs/main --output runs/main/tables
```

The suite is resumable; `metrics.jsonl` is the source of truth. `results.json` is rebuilt
from the journal at the end of a resumed run, so an interrupted process does not lose
completed cells.

## TPU v4 study (tarek-experiments)

The current paper numbers come from a 120-job sweep on a Cloud TPU v4-32
(`2x2x4`, 4 hosts x 4 chips, `us-central2-b`, project `capstone-4907`).

| Item | Value |
| --- | --- |
| Date | November 2026 |
| Hardware | TPU v4-32, 4 VM workers, 4 chips each (16 concurrent jobs) |
| Stack | TorchTPU 0.3.0 (`torch-tpu`), CPU torch build, Python 3.12 (uv-provisioned) |
| Model | timm `convnextv2_huge.fcmae_ft_in22k_in1k_384`, 660,289,640 parameters |
| Weight SHA-256 | `a369c129c37420d25491b042a95146b5f864a897833d8761e87abdaa50ad90a9` |
| Resolution | native 384×384 (timm crop_pct 1.0: resize 384, center crop) |
| Seeds | `46`, `67`, `1101` |
| Batch / optimizer | BS=64, Adam (β1 0.9, β2 0.999), LR 2.5e-4, one TENT update per batch |
| Images per cell | full 50,000 — the archive's complete weather cell (the whole ImageNet validation split) |
| Methods | source (Without-tnt) and tent (With-tnt); no norm baseline |
| Ordering | seeded shuffle; the class-sorted JPEG layout forbids sequential batches |
| Per-job binding | one process per chip via `TPU_VISIBLE_DEVICES` |
| TorchTPU settings | DeferAndFuse eager, tier-2 compilation cache, default medium precision |
| Activation memory | per-stage gradient checkpointing for TENT runs (identical gradients, recomputed in backward) — without it BS=64@384 fwd+bwd exceeds one 32 GiB v4 chip's HBM |
| v4 device access | torch-tpu 0.3.0's autoload counts only VFIO chips; TPU v4 binds via `tpu_v4` (`/dev/accel*`), so `device/tpu.py` force-registers the `tpu` device type once per process |
| Cells | 4 corruptions × 5 severities × 3 seeds × 2 methods = 120 jobs |

Commands (from the repository root):

```bash
scripts/tpu/status.sh                                    # fleet health + disk
scripts/tpu/deploy.sh                                    # stage code+weights, build venv, fetch data
scripts/tpu/launch.sh                                    # start 4 per-host schedulers (16 chips)
scripts/tpu/status.sh                                    # progress (status_host*.jsonl)
scripts/tpu/collect.sh                                   # pull runs/tpu/jobs from all workers
uv run python scripts/build_tarek_experiments.py         # build + verify tarek-experiments/
```

Each job writes `results.json`, `metrics.csv`, and a per-batch `batches.jsonl` with
`seconds` (batch wall time) and `timestamp` (UNIX epoch at batch completion).
`scripts/build_tarek_experiments.py` converts these into the deliverable layout
(`With-tnt/**/Trace.csv`, `Without-tnt/**/Trace.csv` + `batches.csv`, `summary.csv`) and
fails if any of the 120 cells is missing.

Host hygiene: the TPU VMs periodically fill `/var/log/syslog` and `/var/log/kern.log`
with healthAgent zswap/OOM messages (83 GiB observed). `scripts/tpu/prepare_host.sh`
truncates them on setup and installs `/etc/cron.d/tnt-logcap` (truncate at 4 GiB every
10 minutes). The scheduler refuses new jobs below 10 GiB free disk.

## Known deviations from the published TENT setup (TPU study)

1. Weather-only data (4 of 15 corruptions).
2. ConvNeXtV2-Huge adapts LayerNorm affine parameters (110,528 of 660.3M, 0.017%);
   TENT assumes BatchNorm statistics.
3. TPU bf16 "medium" precision instead of CUDA FP32.
4. Accuracy comparisons to published anchors use EATA's weather-only TENT number.

## Known deviations from the paper (pilot GTX-1080 study)

1. Weather-only data, not all 15 corruptions.
2. A 1,000-image subset per cell, not the full 50,000.
3. ConvNeXt-Large adapts LayerNorm affine parameters; TENT assumes BatchNorm.
4. All models run at 224×224, below the native resolution of ConvNeXt-Large (384) and
   ResNet-RS-420 (320).
5. Single GPU; only the ResNet-RS-420 learning rate is tuned. ConvNeXtV2-Huge was
   benchmarked and excluded (4.9 GiB, about 1 image/s on the GTX 1080).
6. Data-loader workers are disabled for the shared-memory reason above.

These deviations are stated in the report and should be stated in any reuse of the
numbers.

## Update-budget control

The large-model tier uses one epoch per cell, so a 1,000-image cell provides about 62 TENT
updates at batch size 16 instead of about 3,125 on the full 50,000-image cell. As a
separate reference control, ResNet-50 TENT was run on seed 46 with the earlier
5,000-image tier and `epochs: 2` (about 156 updates):

| Epochs | Mean error (%) | Severity-5 error (%) |
| ---: | ---: | ---: |
| 1 | 43.5 | 53.2 |
| 2 | 41.2 | 49.5 |

This single-seed control supports the interpretation that part of the gap to the published
TENT weather-only number (39.3) is an update-budget effect, not a different objective.
The control is not part of the current three-seed large-model aggregate; its artifacts are
in `runs/ablations/`.
