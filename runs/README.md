# Run artifacts

This directory is ignored by git except for this file. Each run writes:

```text
runs/<tier>/<model>/imagenet-c_weather_<method>_seed<seed>/
  config.yaml
  metrics.jsonl   # resumable per-cell journal
  metrics.csv
  results.json
```

The seeded suite also writes `*.monitor.csv` next to each run. `runs/<tier>/tables/`
contains the aggregated CSVs and the generated `aggregate.tex` used by the report.

`runs/ablations/` holds controls that are not part of the three-seed aggregate, such as
the two-epoch ResNet-50 TENT update-budget check.

`runs/main/tables/` also contains `batches.csv`, `raw_<model>_<corruption>.csv`
(source-only entropy/loss scatter data), `live_entropy.csv`, `chunked_accuracy.csv`, and
`efficiency.tex` for the adapted-parameter-share and inference-time table.
