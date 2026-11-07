# Contributing

## Setup

```bash
uv sync
uv run tnt-pytorch info
```

## Checks

```bash
uv run ruff check .
uv run ty check
uv run pytest -q
```

Or run everything through the Makefile:

```bash
make check
```

## Where code goes

See `docs/source-layout.md` for the package map and extension contracts. In short:

- `cli/` parses arguments and delegates.
- `config/` owns typed settings and YAML conversion.
- `data/` owns indexing, transforms, readers, loaders, and downloads.
- `models/` owns model factories and checkpoint I/O.
- `adaptation/` owns normalization discovery, entropy, and the TENT step.
- `evaluation/` owns the per-batch engine, benchmark loop, and run artifacts.
- `reporting/` reads artifacts and produces tables/figure data.
- `device/` is the only package that should contain device-specific code.

Keep compatibility shims (`tent.py`, `evaluate.py`) thin. Add a focused test next to the
behaviour you change; the synthetic ImageNet-C fixtures are in `tests/helpers.py`.

## Artifacts

Do not edit generated report data or PDFs by hand. Regenerate:

```bash
uv run python scripts/aggregate.py --runs runs/main --output runs/main/tables
uv run python scripts/fill_report.py
cd latext/short_report && pdflatex main.tex && pdflatex main.tex
```
