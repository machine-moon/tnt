"""Tarek-experiments deliverable to report CSVs and LaTeX fragments.

The deliverable may be partial (a smoke run covering a few cells); every
aggregation falls back to NaN, rendered as an empty cell in CSV and ``--`` in
LaTeX, so a complete run and a partial one produce the same artifact set.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tnt_pytorch.reporting.tables import write_csv

METHODS = ("source", "tent")
CORRUPTIONS = ("snow", "frost", "fog", "brightness")
SEVERITY_FIVE = 5
CHUNKS = 10
SCATTER_SEED = 46
SCATTER_MAX_POINTS = 600

AGGREGATE_FIELDS = [
    "method",
    "seeds",
    "mean_accuracy",
    "std_accuracy",
    "mean_severity5_accuracy",
    "mean_error",
    "std_error",
    "mean_f1_weighted",
    "mean_entropy",
    "mean_loss",
    "adapted_parameter_share",
    "images_per_second",
    "ms_per_image",
    "overhead_pct",
]


@dataclass(frozen=True)
class Cell:
    """One ``summary.csv`` row for a (method, seed, corruption, severity) cell."""

    method: str
    seed: int
    corruption: str
    severity: int
    values: dict[str, Any]

    def num(self, key: str) -> float:
        return _number(self.values.get(key))


@dataclass(frozen=True)
class Batch:
    """One per-batch record from a With-tnt Trace.csv or a Without-tnt batches.csv."""

    method: str
    seed: int
    corruption: str
    severity: int
    step: int
    acc: float
    entropy: float
    loss: float


def load_cells(tarek: Path) -> list[Cell]:
    """Load ``summary.csv`` cells; missing or malformed rows are skipped."""
    cells: list[Cell] = []
    for values in _read_csv(tarek / "summary.csv"):
        try:
            cells.append(
                Cell(
                    method=str(values["method"]),
                    seed=int(values["seed"]),
                    corruption=str(values["corruption"]),
                    severity=int(values["severity"]),
                    values=values,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return cells


def load_batches(tarek: Path, folder: str, method: str, filename: str) -> list[Batch]:
    """Load per-batch traces under ``With-tnt`` (Trace.csv) or ``Without-tnt`` (batches.csv)."""
    root = tarek / folder
    batches: list[Batch] = []
    for path in sorted(root.glob(f"seed-*/*/severity-*/{filename}")):
        seed_text, corruption, severity_text, _ = path.relative_to(root).parts
        try:
            seed = int(seed_text.removeprefix("seed-"))
            severity = int(severity_text.removeprefix("severity-"))
        except ValueError:
            continue
        for row in _read_csv(path):
            step = _number(row.get("step"))
            batches.append(
                Batch(
                    method=method,
                    seed=seed,
                    corruption=corruption,
                    severity=severity,
                    step=int(step) if step == step else 0,
                    acc=_number(row.get("acc")),
                    entropy=_number(row.get("entropy")),
                    loss=_number(row.get("loss")),
                )
            )
    return batches


def aggregate_rows(cells: list[Cell]) -> list[dict[str, Any]]:
    """One row per method: mean and population std over seed-level means."""
    rows: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        members = [cell for cell in cells if cell.method == method]
        if not members:
            continue
        accuracies = _seed_means(members, "accuracy")
        errors = _seed_means(members, "error")
        examples = _total(members, "examples")
        seconds = _total(members, "seconds")
        rows[method] = {
            "method": method,
            "seeds": len({cell.seed for cell in members}),
            "mean_accuracy": statistics.fmean(accuracies),
            "std_accuracy": _spread(accuracies),
            "mean_severity5_accuracy": _mean(_seed_means(members, "accuracy", severity=SEVERITY_FIVE)),
            "mean_error": statistics.fmean(errors),
            "std_error": _spread(errors),
            "mean_f1_weighted": _mean(_seed_means(members, "f1_weighted")),
            "mean_entropy": _mean(_seed_means(members, "entropy")),
            "mean_loss": _mean(_seed_means(members, "loss")),
            "adapted_parameter_share": _mean(_seed_means(members, "adapted_parameter_share")),
            "images_per_second": examples / seconds if seconds else float("nan"),
            "ms_per_image": 1000.0 * seconds / examples if examples else float("nan"),
            "overhead_pct": float("nan"),
        }
    source = rows.get("source")
    if source is not None:
        source["overhead_pct"] = 0.0
    tent = rows.get("tent")
    if tent is not None and source is not None and source["ms_per_image"] == source["ms_per_image"]:
        tent["overhead_pct"] = (tent["ms_per_image"] / source["ms_per_image"] - 1.0) * 100.0
    return [rows[method] for method in METHODS if method in rows]


def slice_rows(cells: list[Cell], key: str) -> list[dict[str, Any]]:
    """Mean accuracy and entropy per method and corruption or severity."""
    grouped: dict[tuple[str, Any], list[Cell]] = {}
    for cell in cells:
        grouped.setdefault((cell.method, getattr(cell, key)), []).append(cell)
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        for value in sorted({group_value for group_method, group_value in grouped if group_method == method}):
            members = grouped[(method, value)]
            rows.append(
                {
                    "method": method,
                    key: value,
                    "seeds": len({cell.seed for cell in members}),
                    "mean_accuracy": _mean(_seed_means(members, "accuracy")),
                    "mean_entropy": _mean(_seed_means(members, "entropy")),
                }
            )
    return rows


def category_figure(cells: list[Cell], key: str, field: str) -> list[dict[str, Any]]:
    """Per-category source/tent means of a summary field, scaled to percent."""
    rows: list[dict[str, Any]] = []
    column = "acc" if field == "accuracy" else "err"
    for value in sorted({getattr(cell, key) for cell in cells}):
        row: dict[str, Any] = {key: value}
        for method in METHODS:
            members = [cell for cell in cells if cell.method == method and getattr(cell, key) == value]
            mean = _mean(_seed_means(members, field))
            row[f"{method}_{column}"] = mean * 100.0 if mean == mean else float("nan")
        rows.append(row)
    return rows


def chunked_figure(batches: list[Batch], field: str, chunks: int = CHUNKS) -> list[dict[str, Any]]:
    """Per-method means of a per-batch field over equal chunks of the severity-5 stream."""
    streams: dict[tuple[str, str, int], list[Batch]] = {}
    for batch in batches:
        if batch.severity == SEVERITY_FIVE:
            streams.setdefault((batch.method, batch.corruption, batch.seed), []).append(batch)
    values: dict[str, dict[int, list[float]]] = {method: {chunk: [] for chunk in range(chunks)} for method in METHODS}
    for (method, _, _), records in streams.items():
        ordered = sorted(records, key=lambda batch: batch.step)
        for index, batch in enumerate(ordered):
            value = getattr(batch, field)
            if value == value:
                values[method][min(chunks - 1, index * chunks // max(len(ordered), 1))].append(value)
    return [
        {"chunk": chunk, **{f"{method}_{field}": _mean(values[method][chunk]) for method in METHODS}}
        for chunk in range(chunks)
    ]


def scatter_rows(batches: list[Batch], corruption: str, seed: int = SCATTER_SEED) -> list[dict[str, Any]]:
    """Source (loss, entropy) points at one seed for the no-TENT scatter panels.

    Evenly decimated to SCATTER_MAX_POINTS per corruption so pgfplots stays far
    below TeX's main-memory limit; the complete per-batch traces ship in the
    deliverable itself, so no information is lost.
    """
    rows = [
        {"loss": batch.loss, "entropy": batch.entropy, "severity": batch.severity}
        for batch in sorted(batches, key=lambda batch: (batch.severity, batch.step))
        if batch.method == "source" and batch.seed == seed and batch.corruption == corruption
    ]
    stride = max(1, -(-len(rows) // SCATTER_MAX_POINTS))
    return rows[::stride]


def latex_aggregate(rows: list[dict[str, Any]], caption: str, label: str) -> str:
    """Booktabs quality table with Source and TENT rows; percent values with std on Acc/Error."""
    by_method = {row["method"]: row for row in rows}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & Acc. $\uparrow$ & Sev-5 acc. $\uparrow$ & Error $\downarrow$ & "
        r"F1$_\mathrm{w}$ $\uparrow$ & Entropy $\downarrow$ & Loss \\",
        r"\midrule",
    ]
    for method, name in (("source", "Source"), ("tent", "TENT")):
        row = by_method.get(method)
        if row is None:
            lines.append(f"{name} & " + " & ".join(["--"] * 6) + r" \\")
            continue
        seeds = int(row["seeds"])
        lines.append(
            f"{name} & {_pm(row['mean_accuracy'], row['std_accuracy'], seeds)} & "
            f"{_fmt(_number(row['mean_severity5_accuracy']) * 100.0, '.1f')} & "
            f"{_pm(row['mean_error'], row['std_error'], seeds)} & "
            f"{_fmt(_number(row['mean_f1_weighted']) * 100.0, '.1f')} & "
            f"{_fmt(_number(row['mean_entropy']), '.3f')} & {_fmt(_number(row['mean_loss']), '.3f')} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def latex_efficiency(rows: list[dict[str, Any]], caption: str, label: str) -> str:
    """Booktabs efficiency table for adapted share, throughput, and overhead."""
    by_method = {row["method"]: row for row in rows}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Adapted share (\%) & Throughput (img/s) & ms/img & Overhead \\",
        r"\midrule",
    ]
    for method, name in (("source", "Source"), ("tent", "TENT")):
        row = by_method.get(method)
        if row is None:
            lines.append(f"{name} & " + " & ".join(["--"] * 4) + r" \\")
            continue
        share = _number(row["adapted_parameter_share"])
        overhead = _number(row["overhead_pct"])
        overhead_text = f"{overhead:+.1f}" + r"\%" if overhead == overhead else "--"
        lines.append(
            f"{name} & {_fmt(share * 100.0, '.3f')} & {_fmt(_number(row['images_per_second']), '.1f')} & "
            f"{_fmt(_number(row['ms_per_image']), '.1f')} & {overhead_text} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def latex_macros(rows: list[dict[str, Any]]) -> str:
    """Headline numbers as plain ``\\newcommand`` macros, ``--`` when the data is missing."""
    by_method = {row["method"]: row for row in rows}
    source = by_method.get("source", {})
    tent = by_method.get("tent", {})
    src_acc = _number(source.get("mean_accuracy")) * 100.0
    tent_acc = _number(tent.get("mean_accuracy")) * 100.0
    definitions = [
        ("SrcAcc", _fmt(src_acc, ".1f")),
        ("TentAcc", _fmt(tent_acc, ".1f")),
        ("AccGain", _fmt(tent_acc - src_acc, ".1f")),
        ("SrcSevFive", _fmt(_number(source.get("mean_severity5_accuracy")) * 100.0, ".1f")),
        ("TentSevFive", _fmt(_number(tent.get("mean_severity5_accuracy")) * 100.0, ".1f")),
        ("SrcErr", _fmt(_number(source.get("mean_error")) * 100.0, ".1f")),
        ("TentErr", _fmt(_number(tent.get("mean_error")) * 100.0, ".1f")),
        (
            "EntropyDrop",
            _fmt(abs(_number(tent.get("mean_entropy")) - _number(source.get("mean_entropy"))), ".3f"),
        ),
        ("Overhead", _fmt(_number(tent.get("overhead_pct")), ".1f")),
        ("AdaptedShare", _fmt(_number(tent.get("adapted_parameter_share")) * 100.0, ".3f")),
        ("Throughput", _fmt(_number(tent.get("images_per_second")), ".1f")),
    ]
    return "".join(rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in definitions)


def write_reports(tarek: Path, output: Path) -> list[Path]:
    """Generate every CSV and LaTeX artifact from a possibly partial deliverable."""
    cells = load_cells(tarek)
    batches = load_batches(tarek, "With-tnt", "tent", "Trace.csv")
    batches += load_batches(tarek, "Without-tnt", "source", "batches.csv")
    output.mkdir(parents=True, exist_ok=True)

    aggregates = aggregate_rows(cells)
    written = [_write(output / "aggregate.csv", AGGREGATE_FIELDS, aggregates)]
    for key, name in (("corruption", "by_corruption.csv"), ("severity", "by_severity.csv")):
        written.append(
            _write(output / name, ["method", key, "seeds", "mean_accuracy", "mean_entropy"], slice_rows(cells, key))
        )
    written.append(
        _write(
            output / "figure_severity.csv",
            ["severity", "source_acc", "tent_acc"],
            category_figure(cells, "severity", "accuracy"),
        )
    )
    written.append(
        _write(
            output / "figure_corruption.csv",
            ["corruption", "source_acc", "tent_acc"],
            category_figure(cells, "corruption", "accuracy"),
        )
    )
    written.append(
        _write(output / "figure_seeds.csv", ["seed", "source_err", "tent_err"], category_figure(cells, "seed", "error"))
    )
    written.append(
        _write(
            output / "figure_live_entropy.csv",
            ["chunk", "source_entropy", "tent_entropy"],
            chunked_figure(batches, "entropy"),
        )
    )
    written.append(
        _write(
            output / "figure_chunked_accuracy.csv", ["chunk", "source_acc", "tent_acc"], chunked_figure(batches, "acc")
        )
    )
    for corruption in CORRUPTIONS:
        written.append(
            _write(
                output / f"scatter_{corruption}.csv", ["loss", "entropy", "severity"], scatter_rows(batches, corruption)
            )
        )

    caption = (
        "Mean over seeds 46, 67, and 1101 on full 5,000-image cells; $\\pm$ is the population "
        "std over seed-level means. Accuracy-style columns are percentages."
    )
    (output / "aggregate.tex").write_text(latex_aggregate(aggregates, caption, "tab:tarek-aggregate"), encoding="utf-8")
    (output / "efficiency.tex").write_text(
        latex_efficiency(
            aggregates,
            "Adapted parameter share and measured compute throughput. Overhead is TENT relative to "
            "the source run; positive values mean slower than source.",
            "tab:tarek-efficiency",
        ),
        encoding="utf-8",
    )
    (output / "macros.tex").write_text(latex_macros(aggregates), encoding="utf-8")
    written += [output / "aggregate.tex", output / "efficiency.tex", output / "macros.tex"]
    return written


def main(argv: list[str] | None = None) -> None:
    """Convert a tarek-experiments deliverable into report tables and figure CSVs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tarek", type=Path, default=Path("tarek-experiments"))
    parser.add_argument("--output", type=Path, default=Path("runs/tarek/tables"))
    args = parser.parse_args(argv)
    if not args.tarek.is_dir():
        raise SystemExit(f"no tarek-experiments directory at {args.tarek}")
    written = write_reports(args.tarek, args.output)
    print(f"wrote {len(written)} report files to {args.output}")


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def _spread(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def _seed_means(cells: list[Cell], field: str, severity: int | None = None) -> list[float]:
    grouped: dict[int, list[float]] = {}
    for cell in cells:
        if severity is not None and cell.severity != severity:
            continue
        value = cell.num(field)
        if value == value:
            grouped.setdefault(cell.seed, []).append(value)
    return [statistics.fmean(group) for _, group in sorted(grouped.items())]


def _total(cells: list[Cell], field: str) -> float:
    total = 0.0
    for cell in cells:
        value = cell.num(field)
        if value == value:
            total += value
    return total


def _fmt(value: float, spec: str) -> str:
    return format(value, spec) if value == value else "--"


def _pm(mean: float, std: float, seeds: int) -> str:
    if mean != mean:
        return "--"
    return f"{mean * 100.0:.1f}$\\pm${std * 100.0:.1f}" if seeds > 1 else f"{mean * 100.0:.1f}"


def _write(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    write_csv(
        path,
        fieldnames,
        ({key: ("" if isinstance(v, float) and v != v else v) for key, v in row.items()} for row in rows),
    )
    return path


__all__ = [
    "AGGREGATE_FIELDS",
    "Batch",
    "Cell",
    "aggregate_rows",
    "category_figure",
    "chunked_figure",
    "latex_aggregate",
    "latex_efficiency",
    "latex_macros",
    "load_batches",
    "load_cells",
    "main",
    "scatter_rows",
    "slice_rows",
    "write_reports",
]
