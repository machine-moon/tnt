"""Tarek report generation over a small synthetic deliverable."""

import csv
from pathlib import Path

from tnt_pytorch.reporting.tarek import main

CORRUPTIONS = ("snow", "fog")
SEVERITIES = (1, 2)
BATCHES = 3
MACROS = (
    "SrcAcc",
    "TentAcc",
    "AccGain",
    "SrcSevFive",
    "TentSevFive",
    "SrcErr",
    "TentErr",
    "EntropyDrop",
    "Overhead",
    "AdaptedShare",
    "Throughput",
)


def _write(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _build_deliverable(tarek: Path) -> None:
    """Two methods x one seed x two corruptions x severities 1-2, three batches per cell."""
    summary: list[list[object]] = []
    for method in ("source", "tent"):
        share = 0.0 if method == "source" else 0.0001
        seconds = 12.0 if method == "source" else 24.0
        folder = "Without-tnt" if method == "source" else "With-tnt"
        for corruption in CORRUPTIONS:
            for severity in SEVERITIES:
                summary.append(
                    [
                        method,
                        46,
                        corruption,
                        severity,
                        192,
                        0.60 + 0.05 * severity,
                        0.40 - 0.05 * severity,
                        0.61,
                        0.9,
                        1.4,
                        share,
                        seconds,
                        62.5,
                    ]
                )
                cell = tarek / folder / "seed-46" / corruption / f"severity-{severity}"
                if method == "source":
                    _write(cell / "Trace.csv", ["acc", "entropy_avg", "time"], [[0.62, 1.35, 1795304550]])
                    _write(
                        cell / "batches.csv",
                        ["step", "acc", "entropy", "loss"],
                        [[i, 0.5 + 0.01 * i, 1.0 + 0.05 * i, 0.8] for i in range(BATCHES)],
                    )
                else:
                    _write(
                        cell / "Trace.csv",
                        ["step", "acc", "entropy", "loss", "time"],
                        [[i, 0.5 + 0.01 * i, 1.0 + 0.05 * i, 0.8, 1795304550 + 10 * i] for i in range(BATCHES)],
                    )
    _write(
        tarek / "summary.csv",
        [
            "method",
            "seed",
            "corruption",
            "severity",
            "examples",
            "accuracy",
            "error",
            "f1_weighted",
            "loss",
            "entropy",
            "adapted_parameter_share",
            "seconds",
            "ms_per_image",
        ],
        summary,
    )


def test_tarek_report_generates_tables(tmp_path: Path) -> None:
    tarek = tmp_path / "tarek-experiments"
    output = tmp_path / "tables"
    _build_deliverable(tarek)

    main(["--tarek", str(tarek), "--output", str(output)])

    with (output / "aggregate.csv").open(encoding="utf-8") as handle:
        aggregate = {row["method"]: row for row in csv.DictReader(handle)}
    assert set(aggregate) == {"source", "tent"}
    assert float(aggregate["tent"]["overhead_pct"]) == 100.0

    with (output / "figure_severity.csv").open(encoding="utf-8") as handle:
        severity = list(csv.DictReader(handle))
    assert [row["severity"] for row in severity] == ["1", "2"]
    assert severity[0]["source_acc"] and severity[0]["tent_acc"]

    macros = (output / "macros.tex").read_text(encoding="utf-8")
    for name in MACROS:
        assert rf"\newcommand{{\{name}}}{{" in macros
    assert r"\newcommand{\SrcSevFive}{--}" in macros  # no severity-5 cells in the synthetic data

    for corruption in CORRUPTIONS:
        scatter = output / f"scatter_{corruption}.csv"
        assert scatter.is_file()
        with scatter.open(encoding="utf-8") as handle:
            assert len(list(csv.DictReader(handle))) == len(SEVERITIES) * BATCHES
