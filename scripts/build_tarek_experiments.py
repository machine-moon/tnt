#!/usr/bin/env python3
"""Build the tarek-experiments directory from collected TPU run artifacts.

Layout (one cell = one corruption at one severity):

    tarek-experiments/
      With-tnt/seed-46/fog/severity-1/Trace.csv     step,acc,entropy,loss,time
      Without-tnt/seed-46/fog/severity-1/Trace.csv  acc,entropy_avg,time  (summary)
      Without-tnt/seed-46/fog/severity-1/batches.csv  per-batch loss/entropy scatter data

Trace rows are per batch of 64: ``step`` counts images seen before the batch,
``time`` is UNIX epoch seconds when the batch finished. Incomplete runs (no
``results.json``) are skipped, so they surface as missing cells. Verification fails when
any of the 2 methods x 3 seeds x 4 corruptions x 5 severities cells is missing.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml

METHOD_DIRS = {"tent": "With-tnt", "source": "Without-tnt"}
SEEDS = (46, 67, 1101)
CORRUPTIONS = ("snow", "frost", "fog", "brightness")
SEVERITIES = (1, 2, 3, 4, 5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/tpu/jobs"))
    parser.add_argument("--output", type=Path, default=Path("tarek-experiments"))
    args = parser.parse_args()

    jobs = list(args.runs.glob("imagenet-c_weather_*_seed*_*_*"))
    if not jobs:
        raise SystemExit(f"no run artifacts under {args.runs}")

    summary: list[dict[str, Any]] = []
    built = 0
    for job in sorted(jobs):
        if not (job / "results.json").is_file():
            print(f"skip {job.name}: incomplete run (no results.json)")
            continue
        batches = _read_batches(job / "batches.jsonl")
        if not batches:
            print(f"skip {job.name}: no batch records")
            continue
        method, seed, corruption, severity = _parse_job(job.name)
        batch_size = _batch_size(job / "config.yaml")

        cell = args.output / METHOD_DIRS[method] / f"seed-{seed}" / corruption / f"severity-{severity}"
        cell.mkdir(parents=True, exist_ok=True)
        if method == "tent":
            _write_trace(cell / "Trace.csv", batches, batch_size)
        else:
            _write_summary(cell / "Trace.csv", batches)
            _write_scatter(cell / "batches.csv", batches, batch_size)
        summary.append(_summary_row(job, method, seed, corruption, severity, batches))
        built += 1

    _write_csv(args.output / "summary.csv", summary)
    missing = _missing_cells(args.output)
    print(f"built {built} cells under {args.output}")
    if missing:
        shown = ", ".join(missing[:10]) + (", ..." if len(missing) > 10 else "")
        raise SystemExit(f"INCOMPLETE: {len(missing)} missing cells: {shown}")
    print("verification: all 120 cells present (2 methods x 3 seeds x 4 corruptions x 5 severities)")


def _parse_job(name: str) -> tuple[str, int, str, int]:
    stem = name.removeprefix("imagenet-c_weather_")
    method, _, rest = stem.partition("_seed")
    seed, _, cell = rest.partition("_")
    corruption, _, severity = cell.rpartition("_")
    return method, int(seed), corruption, int(severity)


def _read_batches(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _batch_size(config_path: Path) -> int:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return int(config["data"]["batch_size"])


def _write_trace(path: Path, batches: list[dict[str, Any]], batch_size: int) -> None:
    rows = [
        {
            "step": int(record["batch"]) * batch_size,
            "acc": record["accuracy"],
            "entropy": record["entropy"],
            "loss": record["loss"],
            "time": record["timestamp"],
        }
        for record in batches
    ]
    _write_csv(path, rows)


def _write_summary(path: Path, batches: list[dict[str, Any]]) -> None:
    examples = sum(int(record["examples"]) for record in batches)

    def weighted(key: str) -> float:
        return sum(record[key] * record["examples"] for record in batches) / examples

    _write_csv(
        path,
        [
            {
                "acc": sum(int(record["correct"]) for record in batches) / examples,
                "entropy_avg": weighted("entropy"),
                "time": sum(record["seconds"] for record in batches),
            }
        ],
    )


def _write_scatter(path: Path, batches: list[dict[str, Any]], batch_size: int) -> None:
    _write_csv(
        path,
        [
            {
                "step": int(record["batch"]) * batch_size,
                "acc": record["accuracy"],
                "entropy": record["entropy"],
                "loss": record["loss"],
            }
            for record in batches
        ],
    )


def _summary_row(
    job: Path,
    method: str,
    seed: int,
    corruption: str,
    severity: int,
    batches: list[dict[str, Any]],
) -> dict[str, Any]:
    result = json.loads((job / "results.json").read_text(encoding="utf-8"))
    row = result["rows"][0]
    seconds = sum(record["seconds"] for record in batches)
    examples = sum(int(record["examples"]) for record in batches)
    return {
        "method": method,
        "seed": seed,
        "corruption": corruption,
        "severity": severity,
        "examples": examples,
        "accuracy": row["accuracy"],
        "error": row["error"],
        "f1_weighted": row["f1_weighted"],
        "loss": row["loss"],
        "entropy": row["entropy"],
        "adapted_parameter_share": result["adaptation"].get("adapted_parameter_share", 0.0),
        "seconds": round(seconds, 2),
        "ms_per_image": round(1000.0 * seconds / examples, 3),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _missing_cells(output: Path) -> list[str]:
    missing: list[str] = []
    for method in METHOD_DIRS.values():
        for seed in SEEDS:
            for corruption in CORRUPTIONS:
                for severity in SEVERITIES:
                    cell = output / method / f"seed-{seed}" / corruption / f"severity-{severity}"
                    if not (cell / "Trace.csv").is_file():
                        missing.append(f"{method}/seed-{seed}/{corruption}/severity-{severity}")
    return missing


if __name__ == "__main__":
    main()
