"""Experiment 5c: choose Modified TENT's alpha and k for one model from its TUNING-subset runs.

    python scripts/choose_modified.py --model levit [--outputs outputs] [--tolerance 0.01]

Reads the ``<model>_e5c_a<alpha>_k<k>_bs<batch>`` runs written by ``scripts/plan.py --only E5C`` (all on
the tuning subset, so the choice never sees the test images) and applies a fixed rule:

1. accuracy of a setting = mean top-1 accuracy over the corruptions and over the tuning batch sizes;
2. alpha = the blend weight with the best accuracy at k = 1 (always 0 for models without BatchNorm);
3. k = the largest update interval whose accuracy, at that alpha, is within ``--tolerance`` (default 1
   point) of the best k = 1 accuracy: the cheapest setting that gives up at most that much accuracy.

It prints the table it used and the flags to pass to ``scripts/plan.py``.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path

PATTERN = re.compile(r"_e5c_a(?P<alpha>[0-9p.]+)_k(?P<k>\d+)_bs(?P<batch>\d+)$")


def read_runs(outputs: Path, model: str) -> dict[tuple[float, int], list[float]]:
    """(alpha, k) -> mean accuracy of each tuning run (one per batch size)."""
    found: dict[tuple[float, int], list[float]] = {}
    for metrics in sorted(outputs.glob(f"{model}_e5c_*/metrics.csv")):
        match = PATTERN.search(metrics.parent.name)
        if not match:
            continue
        with metrics.open(newline="", encoding="utf-8") as handle:
            accuracies = [float(row["accuracy"]) for row in csv.DictReader(handle)]
        if not accuracies:
            continue
        alpha = float(match["alpha"].replace("p", "."))
        found.setdefault((alpha, int(match["k"])), []).append(statistics.fmean(accuracies))
    return found


def choose(
    found: dict[tuple[float, int], list[float]], tolerance: float
) -> tuple[float, int, dict[tuple[float, int], float]]:
    score = {key: statistics.fmean(values) for key, values in found.items()}
    at_k1 = {alpha: value for (alpha, k), value in score.items() if k == 1}
    if not at_k1:
        raise SystemExit("no k = 1 tuning runs found: run scripts/plan.py --only E5C first")
    best_alpha = max(at_k1, key=lambda alpha: (at_k1[alpha], -alpha))
    floor = at_k1[best_alpha] - tolerance
    ks = sorted(k for (alpha, k) in score if alpha == best_alpha)
    best_k = max(k for k in ks if score[(best_alpha, k)] >= floor)
    return best_alpha, best_k, score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="run-name prefix used with scripts/plan.py (e.g. levit)")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--tolerance", type=float, default=0.01, help="accuracy (0-1) we accept to lose for speed")
    args = parser.parse_args()
    found = read_runs(args.outputs, args.model)
    if not found:
        raise SystemExit(f"no {args.model}_e5c_* runs under {args.outputs}")
    alpha, k, score = choose(found, args.tolerance)
    print(f"{'alpha':>6}{'k':>5}{'accuracy':>10}{'runs':>6}")
    for key in sorted(score):
        mark = "  <- chosen" if key == (alpha, k) else ""
        print(f"{key[0]:>6g}{key[1]:>5}{score[key]:>10.4f}{len(found[key]):>6}{mark}")
    flags = f"--modified-k {k}" + (f" --modified-alpha {alpha:g}" if alpha else "")
    print(f"\nModified TENT for {args.model}: alpha={alpha:g}, k={k}")
    print(f"python scripts/plan.py --model {args.model} --only E2,E3,E4 --modified-only {flags}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
