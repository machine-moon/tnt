# Short report

`main.tex` is the academic short report for the tarek-experiments study
(ConvNeXtV2-Huge on ImageNet-C weather, TPU v4-32 / TorchTPU). It reads the
generated tables, macros, and figure CSVs from `runs/tarek/tables/`, so those
must be regenerated before compilation:

```bash
uv run python scripts/tarek_report.py --tarek tarek-experiments --output runs/tarek/tables
```

The smoke deliverable can be used for a structural compile check with a
placeholder-generating run:

```bash
uv run python scripts/tarek_report.py --tarek /tmp/opencode/tarek_smoke --output runs/tarek/tables
```

Then compile from this directory (twice, for cross-references):

```bash
cd latext/short_report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

All prose numbers come from `macros.tex` (`\SrcAcc`, `\TentAcc`, `\AccGain`,
`\SrcSevFive`, `\TentSevFive`, `\SrcErr`, `\TentErr`, `\EntropyDrop`,
`\Overhead`, `\AdaptedShare`, `\Throughput`), so the text cannot drift from
the run directory. The diagrams are standalone TikZ/pgfplots fragments in
`../diagrams/`; `main.tex` includes them inside figure environments.
`tent_architecture.tex` is the TENT computation graph on ConvNeXtV2-Huge and
`protocol.tex` is the TPU execution pipeline. The former three-model figures
read `runs/tarek/tables/figure_*.csv` and `scatter_*.csv` directly through
pgfplots `\addplot table{...}` in `main.tex`.

The old GTX-1080 three-model study is summarized as a short pilot section
inside `main.tex` (Section "Pilot study").
