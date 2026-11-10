"""Build the report tables from ``outputs/*/metrics.csv`` and write ``outputs/summary.md``.

    python analysis/summarize.py [--outputs outputs] [--prefix levit]

Run names follow scripts/levit_plan.py: <prefix>_e1_source, _e2_norm, _e3_tent, _e4_*, _e5_*, _e7_*.
Errors are top-1 error rates. "Gain kept" is (source error - variant error) / (source error - full
TENT error), so 100% means the variant matches full TENT and 0% means it did no better than the
source model. "Cost saved" compares mean time per batch (and peak memory) with full TENT at batch 64.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from common import load_metrics as load
from common import mean, pct, select


def table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def main_table(rows: list[dict[str, Any]], p: str) -> str:
    runs = [(f"{p}_e1_source", "source"), (f"{p}_e2_norm", "BN stats only"), (f"{p}_e3_tent", "TENT")]
    present = [(run, label) for run, label in runs if select(rows, run=run)]
    if not present:
        return "_no e1/e2/e3 results found_"
    severities = sorted({r["severity"] for run, _ in present for r in select(rows, run=run)})
    corruptions = sorted({r["corruption"] for run, _ in present for r in select(rows, run=run)})
    body = []
    for severity in severities:
        for corruption in [*corruptions, "(mean)"]:
            cells = [str(severity), corruption]
            for run, _ in present:
                chosen = select(rows, run=run, severity=severity)
                if corruption != "(mean)":
                    chosen = [r for r in chosen if r["corruption"] == corruption]
                cells.append(pct(mean([r["error"] for r in chosen])) if chosen else "-")
            body.append(cells)
    return table(["severity", "corruption", *[label for _, label in present]], body)


def variant_table(rows: list[dict[str, Any]], p: str) -> str:
    def sev5(run: str) -> list[dict[str, Any]]:
        return select(rows, run=run, severity=5, loop=0)

    source, full = sev5(f"{p}_e1_source"), sev5(f"{p}_e3_tent")
    if not source or not full:
        return "_needs e1 and e3 (severity 5)_"
    error_source, error_full = mean([r["error"] for r in source]), mean([r["error"] for r in full])
    time_full, memory_full = mean([r["mean_batch_ms"] for r in full]), mean([r["peak_memory_mb"] for r in full])
    entries = [("source (no adaptation)", source), ("full TENT", full)]
    entries += [
        (run.removeprefix(f"{p}_e5_"), sev5(run))
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{p}_e5_")})
    ]
    body = []
    for label, chosen in entries:
        if not chosen:
            continue
        error = mean([r["error"] for r in chosen])
        millis, memory = mean([r["mean_batch_ms"] for r in chosen]), mean([r["peak_memory_mb"] for r in chosen])
        gain = (error_source - error) / (error_source - error_full) if error_source != error_full else float("nan")
        body.append(
            [
                label,
                pct(error),
                pct(gain),
                f"{millis:.1f}",
                pct(1 - millis / time_full) if time_full else "n/a",
                f"{memory:.0f}",
                pct(1 - memory / memory_full) if memory_full else "n/a",
                f"{mean([r['fraction_used'] for r in chosen]):.2f}",
                f"{mean([r['batches_skipped'] for r in chosen]):.1f}",
                f"{int(chosen[0]['trainable_params']):,}",
            ]
        )
    header = [
        "variant",
        "error",
        "gain kept",
        "ms/batch",
        "time saved",
        "peak MB",
        "memory saved",
        "used",
        "skipped",
        "params",
    ]
    return table(header, body)


def batch_table(rows: list[dict[str, Any]], p: str) -> str:
    sweep = [r for r in rows if r["run"].startswith(f"{p}_e4_")]
    if not sweep:
        return "_no e4 results found_"
    sizes = sorted({r["batch_size"] for r in sweep})
    body = []
    for method in ("norm", "tent"):
        cells = [method]
        for size in sizes:
            chosen = [r for r in sweep if r["method"] == method and r["batch_size"] == size]
            cells.append(pct(mean([r["error"] for r in chosen])) if chosen else "-")
        body.append(cells)
    body.append(
        [
            "time/batch (tent, ms)",
            *[
                f"{mean([r['mean_batch_ms'] for r in sweep if r['method'] == 'tent' and r['batch_size'] == s]):.1f}"
                for s in sizes
            ],
        ]
    )
    return table(["method \\ batch size", *map(str, sizes)], body)


def continual_table(rows: list[dict[str, Any]], p: str) -> str:
    stream = select(rows, run=f"{p}_e7_continual")
    if not stream:
        return "_no e7 results found_"
    loops = sorted({r["loop"] for r in stream})
    corruptions = list(dict.fromkeys(r["corruption"] for r in stream))
    reference = {c: mean([r["error"] for r in select(rows, run=f"{p}_e7_ref_tent", corruption=c)]) for c in corruptions}
    source = {c: mean([r["error"] for r in select(rows, run=f"{p}_e7_ref_source", corruption=c)]) for c in corruptions}
    body = [
        [
            str(loop),
            *[
                pct(mean([r["error"] for r in stream if r["loop"] == loop and r["corruption"] == c]))
                for c in corruptions
            ],
        ]
        for loop in loops
    ]
    body.append(["episodic TENT (reference)", *[pct(reference[c]) for c in corruptions]])
    body.append(["source (reference)", *[pct(source[c]) for c in corruptions]])
    return table(["pass", *corruptions], body)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--prefix", default="levit")
    args = parser.parse_args()
    rows = load(args.outputs)
    if not rows:
        raise SystemExit(f"no metrics.csv files under {args.outputs}")
    text = "\n\n".join(
        [
            f"# Results summary ({args.prefix})",
            "## Error by severity and corruption (e1, e2, e3)\n\n" + main_table(rows, args.prefix),
            "## Cost-mitigation variants at severity 5 (e5)\n\n" + variant_table(rows, args.prefix),
            "## Batch-size sweep, mean error at severity 5 (e4)\n\n" + batch_table(rows, args.prefix),
            "## Continual adaptation, error by pass at severity 5 (e7)\n\n" + continual_table(rows, args.prefix),
        ]
    )
    (args.outputs / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
