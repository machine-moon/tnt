"""CSV and LaTeX table generation."""

from __future__ import annotations

import csv
import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tnt_pytorch.reporting.runs import Run, group, group_order, method_name, model_name, run_order


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    """Write a CSV with a stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def pivot(rows: list[dict[str, Any]], index: str, value: str, *, scale: float = 1.0) -> list[dict[str, Any]]:
    """Pivot long slice rows into one column per model/method for pgfplots."""
    columns = sorted({f"{row['model']}_{row['method']}" for row in rows})
    keyed: dict[Any, dict[str, Any]] = {}
    for row in rows:
        key = row[index]
        keyed.setdefault(key, {index: key})
        keyed[key][f"{row['model']}_{row['method']}"] = float(row[value]) * scale
    return [
        {index: key, **{column: values.get(column, float("nan")) for column in columns}}
        for key, values in sorted(keyed.items())
    ]


def summarize(runs: list[Run]) -> list[dict[str, Any]]:
    """One row per run with seed-level means."""
    fields = ("accuracy", "f1_macro", "f1_weighted", "precision_weighted", "recall_weighted", "entropy", "loss")
    return [
        {
            "model": run.model,
            "method": run.method,
            "seed": run.seed,
            "examples": run.examples,
            "mean_error": run.mean_error,
            "severity5_mean_error": run.severity5_error,
            **{f"mean_{field}": run.mean(field) for field in fields},
        }
        for run in sorted(runs, key=run_order)
    ]


def aggregate(runs: list[Run]) -> list[dict[str, Any]]:
    """Aggregate runs across seeds with mean and standard deviation."""
    rows: list[dict[str, Any]] = []
    grouped = group(runs, ("model", "method"))
    for (model, method), members in sorted(grouped.items(), key=lambda item: group_order(item[0])):
        errors = [run.mean_error for run in members]
        accuracies = [run.mean("accuracy") for run in members]
        severity5 = [run.severity5_error for run in members]
        rows.append(
            {
                "model": model,
                "method": method,
                "seeds": len(members),
                "mean_error": statistics.fmean(errors),
                "std_error": statistics.pstdev(errors) if len(errors) > 1 else 0.0,
                "mean_severity5_error": statistics.fmean(severity5),
                "std_severity5_error": statistics.pstdev(severity5) if len(severity5) > 1 else 0.0,
                "mean_accuracy": statistics.fmean(accuracies),
                "std_accuracy": statistics.pstdev(accuracies) if len(accuracies) > 1 else 0.0,
                "mean_severity5_accuracy": 1.0 - statistics.fmean(severity5),
                "mean_f1_weighted": statistics.fmean(run.mean("f1_weighted") for run in members),
                "mean_f1_macro": statistics.fmean(run.mean("f1_macro") for run in members),
                "mean_entropy": statistics.fmean(run.mean("entropy") for run in members),
                "mean_loss": statistics.fmean(run.mean("loss") for run in members),
                "adapted_parameter_share": statistics.fmean(run.adapted_share for run in members),
                "images_per_second": weighted_throughput(members),
            }
        )
    return rows


def weighted_throughput(runs: Iterable[Run]) -> float:
    """Examples per second over all batches in a group."""
    seconds = sum(run.compute_seconds for run in runs)
    examples = sum(run.batch_examples for run in runs)
    return examples / seconds if seconds else float("nan")


def slice_rows(runs: list[Run], key: str) -> list[dict[str, Any]]:
    """Aggregate a metric over one categorical field such as severity or corruption."""
    grouped: dict[tuple[str, str, Any], list[Run]] = {}
    for run in runs:
        for value in sorted({row[key] for row in run.rows}):
            grouped.setdefault((run.model, run.method, value), []).append(run)

    rows: list[dict[str, Any]] = []
    for (model, method, value), members in sorted(
        grouped.items(), key=lambda item: group_order(item[0][:2]) + (item[0][2],)
    ):
        rows.append(
            {
                "model": model,
                "method": method,
                key: value,
                "seeds": len(members),
                "mean_error": statistics.fmean(run.mean("error", **{key: value}) for run in members),
                "mean_accuracy": statistics.fmean(run.mean("accuracy", **{key: value}) for run in members),
                "mean_f1_weighted": statistics.fmean(run.mean("f1_weighted", **{key: value}) for run in members),
                "mean_entropy": statistics.fmean(run.mean("entropy", **{key: value}) for run in members),
            }
        )
    return rows


def latex_table(rows: list[dict[str, Any]], caption: str, label: str) -> str:
    """LaTeX accuracy/F1/entropy table."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Model & Method & Acc. $\uparrow$ & Sev-5 acc. $\uparrow$ & Error $\downarrow$ & "
        r"F1$_\mathrm{w}$ $\uparrow$ & Entropy & Loss \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{model_name(row['model'])} & {method_name(row['method'])} & "
            f"{row['mean_accuracy']:.3f}$\\pm${row['std_accuracy']:.3f} & "
            f"{row['mean_severity5_accuracy']:.3f} & {row['mean_error']:.3f} & "
            f"{row['mean_f1_weighted']:.3f} & {row['mean_entropy']:.3f} & {row['mean_loss']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def latex_efficiency(rows: list[dict[str, Any]], caption: str, label: str) -> str:
    """LaTeX table for adapted parameter share and inference cost."""
    source_ms = {
        row["model"]: 1000.0 / row["images_per_second"]
        for row in rows
        if row["method"] == "source" and row["images_per_second"] == row["images_per_second"]
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Method & Adapted share (\%) & Throughput (img/s) & ms/img & Overhead \\",
        r"\midrule",
    ]
    for row in rows:
        ips = row["images_per_second"]
        ms = 1000.0 / ips if ips == ips and ips > 0 else float("nan")
        baseline = source_ms.get(row["model"], float("nan"))
        overhead = (ms / baseline - 1.0) * 100.0 if ms == ms and baseline == baseline and baseline > 0 else float("nan")
        lines.append(
            f"{model_name(row['model'])} & {method_name(row['method'])} & "
            f"{row['adapted_parameter_share'] * 100:.3f} & {ips:.1f} & {ms:.1f} & "
            f"{overhead:+.1f}"
            r"\% \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


__all__ = [
    "aggregate",
    "latex_efficiency",
    "latex_table",
    "pivot",
    "slice_rows",
    "summarize",
    "weighted_throughput",
    "write_csv",
]
