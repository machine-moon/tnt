# Source layout

The package is organized by responsibility rather than by file type, so a change usually
has one obvious home. Public import paths such as `tnt_pytorch.evaluate` and
`tnt_pytorch.tent` are kept as thin compatibility modules.

```text
src/tnt_pytorch/
  cli/            argument parsing and command handlers (`eval`, `download`, `info`)
  config/         typed config sections and YAML/JSON conversion
  data/           indexing, layouts, transforms, dataset readers, loaders, download
    download/     checksums, HTTP range download, safe tar extraction
  models/         model config, torchvision/timm/custom factories, checkpoints
  adaptation/     normalization discovery, entropy, TENT wrapper and update
  evaluation/     per-batch engine, adaptation setup, benchmark orchestration, artifacts
  reporting/      run discovery, aggregate tables, figure data, report CLI
  device/         resolve.py (device selection) and runtime.py (seed, sync, autocast)
  metrics.py      confusion matrix and accuracy/F1/loss/entropy accumulator
  norm.py         BatchNorm target-statistics baseline
  tent.py         compatibility re-export of tnt_pytorch.adaptation
  evaluate.py     compatibility re-export of tnt_pytorch.evaluation
```

## Runtime flow

```text
tnt-pytorch eval
  -> cli.eval
  -> config.load_yaml + overrides
  -> evaluation.run_benchmark
       -> models.build_model
       -> evaluation.setup_adaptation
       -> data.build_dataset + data.make_loader
       -> evaluation.evaluate (per batch)
       -> metrics.MetricAccumulator
       -> evaluation.artifacts.save_run
  -> reporting.cli (separate command)
       -> reporting.runs.load_runs
       -> reporting.tables + reporting.figures
```

The evaluation engine does not know about report layout. The reporting layer only reads
run artifacts (`results.json`, `metrics.jsonl`, `batches.jsonl`) and never imports the
model or data code.

## Where to change what

| Task | File(s) |
| --- | --- |
| Add a CLI flag | `cli/parser.py`, `cli/eval.py` |
| Add a config field | `config/sections.py`; update `cfgs/*.yaml` |
| Support a new dataset layout | `data/layouts.py`, `data/dataset.py` |
| Change image preprocessing | `data/transforms.py` |
| Add a model family | `models/factories.py`, `models/config.py` |
| Add a checkpoint format | `models/checkpoints.py` |
| Change normalization handling | `adaptation/affine.py` |
| Enable activation checkpointing | `models/checkpointing.py` |
| Force TPU v4 device registration | `device/tpu.py` |
| Change the entropy objective | `adaptation/entropy.py`, `adaptation/core.py` |
| Add an adaptation method | `config/sections.py`, `evaluation/adaptation.py` |
| Change per-batch metrics | `evaluation/engine.py`, `metrics.py` |
| Change run artifacts | `evaluation/artifacts.py` |
| Add a report table | `reporting/tables.py` |
| Add a figure data source | `reporting/figures.py`, `latext/diagrams/` |
| Add a download backend | `data/download/http.py` |

## Extension contracts

`ModelSpec` is the boundary between model construction and evaluation. A new factory must
return an `nn.Module` and a `ModelSpec` with the preprocessing recipe.

`AdaptConfig.method` selects the adaptation branch in
`evaluation.adaptation.setup_adaptation`. A new method should return a wrapper with
`forward(x)`, an optional `reset()`, and a JSON-friendly adaptation summary.

`BatchRecord` is the per-batch artifact contract. It carries accuracy, loss, entropy, and
GPU seconds; downstream report code should not need to know which method produced it.

## Scripts

| Script | Purpose |
| --- | --- |
| `scripts/tpu/status.sh` | TPU fleet health: node state, per-host disk/memory, sweep progress |
| `scripts/tpu/deploy.sh` | stage code + frozen weights on every worker, build the TorchTPU venv, fetch data |
| `scripts/tpu/launch.sh` | start the per-host scheduler on every worker (16 concurrent jobs) |
| `scripts/tpu/collect.sh` | pull run artifacts from all workers into `runs/tpu/jobs` |
| `scripts/tpu/schedule.py` | per-host scheduler: one job per chip (`TPU_VISIBLE_DEVICES`), retries, disk guard |
| `scripts/tpu/prepare_host.sh` | host-side environment setup, run by `deploy.sh` |
| `scripts/build_tarek_experiments.py` | convert run artifacts into `tarek-experiments/` and verify completeness |
| `scripts/tarek_report.py` | convert `tarek-experiments/` into report CSVs and LaTeX fragments (`make tarek-report`) |
| `scripts/freeze_weights.py` | freeze a pretrained model into a portable checkpoint |
| `scripts/aggregate.py` | legacy GTX-1080 pilot report aggregation |
| `scripts/monitor.py` | local GPU resource monitor |

## Style

- Keep modules under roughly 250 lines; split by responsibility, not by line count.
- Prefer small pure helpers over long loops with many concerns.
- Use explicit dataclasses/TypedDicts at boundaries and `Any` only for third-party values.
- Keep public symbols in `__all__`, and keep compatibility shims thin.
- After changes run `uv run ruff check .`, `uv run ty check`, and `uv run pytest -q`.
- Regenerate report artifacts with `uv run python scripts/aggregate.py`; regenerate the
  report with `pdflatex` from `latext/short_report/`.
