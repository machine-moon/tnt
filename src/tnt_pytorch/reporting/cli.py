"""Command-line report generation."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any

from tnt_pytorch.reporting.figures import write_batches, write_live_curves, write_raw_scatter
from tnt_pytorch.reporting.runs import Run, group, load_runs, short_model
from tnt_pytorch.reporting.tables import (
    aggregate,
    latex_efficiency,
    latex_table,
    pivot,
    slice_rows,
    summarize,
    write_csv,
)


def main(argv: list[str] | None = None) -> None:
    """Aggregate runs and write CSV/LaTeX artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/main"))
    parser.add_argument("--output", type=Path, default=Path("runs/main/tables"))
    args = parser.parse_args(argv)

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit(f"no results under {args.runs}")

    args.output.mkdir(parents=True, exist_ok=True)
    aggregates = aggregate(runs)
    _write_core_tables(runs, aggregates, args.output)
    _write_figure_tables(runs, aggregates, args.output)
    _write_latex(aggregates, args.output)
    print(f"wrote {len(runs)} runs and {len(aggregates)} aggregate rows to {args.output}")


def _write_core_tables(runs: list[Run], aggregates: list[dict[str, Any]], output: Path) -> None:
    summary = summarize(runs)
    write_csv(output / "runs.csv", list(summary[0]), summary)
    write_csv(output / "aggregate.csv", list(aggregates[0]), aggregates)

    by_corruption = slice_rows(runs, "corruption")
    by_severity = slice_rows(runs, "severity")
    write_csv(output / "by_corruption.csv", list(by_corruption[0]), by_corruption)
    write_csv(output / "by_severity.csv", list(by_severity[0]), by_severity)
    for key, rows in (("severity", by_severity), ("corruption", by_corruption)):
        wide = pivot(rows, key, "mean_error", scale=100.0)
        write_csv(output / f"figure_{key}.csv", list(wide[0]), wide)


def _write_figure_tables(runs: list[Run], aggregates: list[dict[str, Any]], output: Path) -> None:
    frost_rows = _frost_rows(runs)
    write_csv(output / "figure_frost.csv", list(frost_rows[0]), frost_rows)
    write_csv(
        output / "figure_methods.csv",
        ["code", "label", "model", "method", "error_pct", "f1_weighted", "f1_macro", "entropy"],
        [
            {
                "code": f"{short_model(row['model'])}-{row['method']}",
                "label": f"{row['model']}/{row['method']}",
                "model": row["model"],
                "method": row["method"],
                "error_pct": row["mean_error"] * 100,
                "f1_weighted": row["mean_f1_weighted"],
                "f1_macro": row["mean_f1_macro"],
                "entropy": row["mean_entropy"],
            }
            for row in aggregates
        ],
    )
    _write_seed_table(runs, output)
    write_batches(runs, output)
    write_raw_scatter(runs, output)
    write_live_curves(runs, output)


def _frost_rows(runs: list[Run]) -> list[dict[str, Any]]:
    grouped = group(runs, ("model", "method"))
    rows: list[dict[str, Any]] = []
    for severity in (1, 2, 3, 4, 5):
        row: dict[str, Any] = {"severity": severity}
        for (model, method), members in grouped.items():
            column = f"{short_model(model)}_{method}"
            row[column] = (
                statistics.fmean(run.mean("error", corruption="frost", severity=severity) for run in members) * 100.0
            )
        rows.append(row)
    return rows


def _write_seed_table(runs: list[Run], output: Path) -> None:
    columns = sorted({f"{short_model(run.model)}_{run.method}" for run in runs})
    seeds: dict[int, dict[str, Any]] = {}
    for run in runs:
        column = f"{short_model(run.model)}_{run.method}"
        seeds.setdefault(run.seed, {"seed": run.seed})[column] = run.mean_error * 100
    write_csv(
        output / "figure_seeds.csv",
        ["seed", *columns],
        [seeds[seed] for seed in sorted(seeds)],
    )


def _write_latex(aggregates: list[dict[str, Any]], output: Path) -> None:
    (output / "efficiency.tex").write_text(
        latex_efficiency(
            aggregates,
            "Adapted parameter share and measured compute throughput. Overhead is relative to the "
            "same model's source run; positive values mean slower than source.",
            "tab:efficiency",
        ),
        encoding="utf-8",
    )
    (output / "aggregate.tex").write_text(
        latex_table(
            aggregates,
            "Accuracy (primary), severity-5 accuracy, error, weighted F1, entropy, and loss over three seeds.",
            "tab:aggregate",
        ),
        encoding="utf-8",
    )


__all__ = ["main"]
