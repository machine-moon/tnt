# Graph Report - tnt  (2026-11-21)

## Corpus Check
- 100 files · ~24,240 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 191 file(s) not represented in the graph (top: .csv 181, (none) 5, .tex 3)
- WARNING: 191 of 291 files seen (66%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 961 nodes · 1961 edges · 50 communities (31 shown, 19 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 96 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `691c7f93`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- cli.py
- pathlib
- tarek.py
- argparse
- tnt_pytorch/__init__.py
- config/__init__.py
- adapt
- data
- data
- data
- data
- MetricAccumulator
- adaptation.py
- test_checkpointing.py
- layouts.py
- typing
- benchmark.py
- runtime.py
- ImageNetC
- engine.py
- setup_adaptation
- transforms.py
- artifacts.py
- make_loader
- eval.py
- test_data.py
- Reproducibility record
- TENT paper notes
- ci.yml
- data/__init__.py
- Test-time adaptation baselines for ImageNet-C weather
- Contributing
- Source layout
- prepare_host.sh
- data/README.md
- short_report/README.md
- runs/README.md
- run_experiments.sh
- run_guarded.sh
- collect.sh
- deploy.sh
- launch.sh
- status.sh
- weights/README.md
- tnt-pytorch

## God Nodes (most connected - your core abstractions)
1. `Run` - 29 edges
2. `run_benchmark()` - 28 edges
3. `Config` - 21 edges
4. `MetricAccumulator` - 21 edges
5. `setup_adaptation()` - 19 edges
6. `evaluate()` - 18 edges
7. `build_model()` - 18 edges
8. `ImageNetC` - 17 edges
9. `resolve_device()` - 15 edges
10. `write_reports()` - 15 edges

## Surprising Connections (you probably didn't know these)
- `Implementation mapping` --references--> `Tent`  [INFERRED]
  docs/tent-paper-notes.md → src/tnt_pytorch/adaptation/core.py
- `Metrics and artifacts` --references--> `MetricAccumulator`  [INFERRED]
  README.md → src/tnt_pytorch/metrics.py
- `Data` --references--> `ImageNetC`  [INFERRED]
  docs/reproducibility.md → src/tnt_pytorch/data/dataset.py
- `Source layout` --references--> `evaluate()`  [INFERRED]
  docs/source-layout.md → src/tnt_pytorch/evaluation/engine.py
- `Extension contracts` --references--> `ModelSpec`  [INFERRED]
  docs/source-layout.md → src/tnt_pytorch/models/config.py

## Import Cycles
- None detected.

## Communities (50 total, 19 thin omitted)

### Community 0 - "cli.py"
Cohesion: 0.07
Nodes (28): _frost_rows(), main(), _write_core_tables(), _write_figure_tables(), _write_latex(), _write_seed_table(), _chunked(), _scatter_rows() (+20 more)

### Community 1 - "pathlib"
Cohesion: 0.08
Nodes (15): safe_extract(), md5sum(), verify_md5(), download_file(), _stream_to_file(), _concatenate(), download_parallel(), _prepare_chunk() (+7 more)

### Community 2 - "tarek.py"
Cohesion: 0.10
Nodes (23): aggregate_rows(), Batch, category_figure(), Cell, chunked_figure(), _fmt(), latex_aggregate(), latex_efficiency() (+15 more)

### Community 3 - "argparse"
Cohesion: 0.05
Nodes (32): build_corruption(), _load(), main(), _batch_size(), main(), _missing_cells(), _parse_job(), _read_batches() (+24 more)

### Community 4 - "tnt_pytorch/__init__.py"
Cohesion: 0.06
Nodes (28): main(), main(), softmax_entropy(), _accelerator(), device_info(), _parse_index(), resolve_device(), _tpu_available() (+20 more)

### Community 5 - "config/__init__.py"
Cohesion: 0.10
Nodes (13): _coerce(), _from_dict(), jsonable(), load_yaml(), AdaptConfig, DataConfig, resolve_normalize(), RuntimeConfig (+5 more)

### Community 6 - "adapt"
Cohesion: 0.05
Nodes (36): adapt, beta1, beta2, episodic, epochs, gradient_checkpoint, lr, method (+28 more)

### Community 7 - "data"
Cohesion: 0.06
Nodes (33): adapt, episodic, epochs, lr, method, momentum, optimizer, steps (+25 more)

### Community 8 - "data"
Cohesion: 0.06
Nodes (33): adapt, episodic, epochs, lr, method, momentum, optimizer, steps (+25 more)

### Community 9 - "data"
Cohesion: 0.06
Nodes (32): adapt, episodic, epochs, lr, method, momentum, optimizer, steps (+24 more)

### Community 10 - "data"
Cohesion: 0.06
Nodes (32): adapt, episodic, epochs, lr, method, momentum, optimizer, steps (+24 more)

### Community 11 - "MetricAccumulator"
Cohesion: 0.09
Nodes (16): Citation, Data, Environment, Experiments, Frozen weights, Metrics and artifacts, Monitoring, Report (+8 more)

### Community 12 - "adaptation.py"
Cohesion: 0.14
Nodes (4): collect_stats(), configure_model(), Norm, parameter_summary()

### Community 13 - "test_checkpointing.py"
Cohesion: 0.11
Nodes (11): _checkpoint_module(), enable_gradient_checkpointing(), _assert_identical_gradients(), Block, Stage, Staged, StageFallback, test_block_checkpointing_preserves_gradients() (+3 more)

### Community 14 - "layouts.py"
Cohesion: 0.20
Nodes (10): make_indices(), _base_directory(), _flat_layout(), _imagefolder_layout(), Layout, _npy_layout(), resolve_layout(), _sorted_directories() (+2 more)

### Community 15 - "typing"
Cohesion: 0.08
Nodes (16): _affine_enabled(), _affine_parameters(), check_model(), collect_params(), configure_model(), _is_norm(), NoAdaptableNormalizationError, _norm_modules() (+8 more)

### Community 16 - "benchmark.py"
Cohesion: 0.17
Nodes (9): Config, configure_determinism(), read_completed_cells(), _build_result(), _normalization_stats(), _print_cell(), run_benchmark(), _run_cell() (+1 more)

### Community 17 - "runtime.py"
Cohesion: 0.15
Nodes (7): autocast(), compile_model(), move_batch(), move_model(), pin_memory(), seed_everything(), sync()

### Community 19 - "ImageNetC"
Cohesion: 0.15
Nodes (3): Data, build_dataset(), ImageNetC

### Community 20 - "engine.py"
Cohesion: 0.21
Nodes (4): synchronize(), _batch_record(), evaluate(), _run_batch()

### Community 22 - "setup_adaptation"
Cohesion: 0.15
Nodes (5): Extension contracts, build_optimizer(), reset(), setup_adaptation(), BatchRecord

### Community 23 - "transforms.py"
Cohesion: 0.26
Nodes (4): build_transform(), ImageTransform, _resize_center_crop(), _to_tensor()

### Community 24 - "artifacts.py"
Cohesion: 0.16
Nodes (8): dump_yaml(), append_jsonl(), _merged_rows(), _results_payload(), save_run(), _write_metrics_csv(), BenchmarkResult, _mean()

### Community 28 - "eval.py"
Cohesion: 0.11
Nodes (8): _apply_overrides(), _prepare_output(), _print_results(), run_eval(), _run_name(), run_info(), main(), build_parser()

### Community 29 - "test_data.py"
Cohesion: 0.29
Nodes (8): write_imagenet_c(), write_imagenet_c_npy(), test_imagefolder_layout(), test_npy_layout_and_severity_slice(), test_only_weather_corruptions_are_accepted(), test_order_subset_and_worker_independence(), test_shuffle_keeps_a_fixed_subset(), test_timm_style_resize_and_normalization()

### Community 30 - "Reproducibility record"
Cohesion: 0.20
Nodes (9): Commands, Environment, Frozen weights, Known deviations from the paper (pilot GTX-1080 study), Known deviations from the published TENT setup (TPU study), Reproducibility record, Seeds and protocol, TPU v4 study (tarek-experiments) (+1 more)

### Community 31 - "TENT paper notes"
Cohesion: 0.18
Nodes (10): Algorithm, Caveat, Feature modulation, ImageNet-C results from the paper, ImageNet settings from the paper, Implementation mapping, Objective, Project scope (+2 more)

### Community 32 - "ci.yml"
Cohesion: 0.18
Nodes (10): jobs, pytorch, name, on, pull_request, push, runs-on, steps (+2 more)

### Community 35 - "Test-time adaptation baselines for ImageNet-C weather"
Cohesion: 0.25
Nodes (7): Comparability rules used in the report, Other methods worth citing, Severity-5 anchors from later work, TENT paper anchors (Wang et al., ICLR 2021), Test-time adaptation baselines for ImageNet-C weather, This study (for reference), Weather-only reference (published)

### Community 36 - "Contributing"
Cohesion: 0.33
Nodes (5): Artifacts, Checks, Contributing, Setup, Where code goes

### Community 37 - "Source layout"
Cohesion: 0.33
Nodes (5): Runtime flow, Scripts, Source layout, Style, Where to change what

## Knowledge Gaps
- **2 isolated node(s):** `PATH`, `tnt-pytorch`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 477 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **19 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `MetricAccumulator` connect `MetricAccumulator` to `tnt_pytorch/__init__.py`, `benchmark.py`, `engine.py`, `setup_adaptation`, `artifacts.py`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Are the 13 inferred relationships involving `Run` (e.g. with `_frost_rows()` and `_write_core_tables()`) actually correct?**
  _`Run` has 13 INFERRED edges - model-reasoned connections that need verification._
- **What connects `PATH`, `tnt-pytorch` to the rest of the system?**
  _2 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06631578947368422 - nodes in this community are weakly interconnected._
- **Why does `ImageNetC` connect `ImageNetC` to `data/__init__.py`, `argparse`, `test_data.py`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `run_benchmark()` (e.g. with `.validate()` and `BenchmarkResult`) actually correct?**
  _`run_benchmark()` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Should `pathlib` be split into smaller, more focused modules?**
  _Cohesion score 0.07686932215234102 - nodes in this community are weakly interconnected._