#!/usr/bin/env python3
"""Fill the report's headline macros from the aggregate CSV."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, default=Path("runs/main/tables/aggregate.csv"))
    parser.add_argument("--report", type=Path, default=Path("latext/short_report/main.tex"))
    args = parser.parse_args()
    rows = list(csv.DictReader(args.aggregate.open(encoding="utf-8")))
    errors = {(row["model"], row["method"]): float(row["mean_error"]) * 100 for row in rows}
    accuracies = {(row["model"], row["method"]): float(row["mean_accuracy"]) * 100 for row in rows}
    macros = {
        "OurRSource": ("resnet50", "source"),
        "OurRNorm": ("resnet50", "norm"),
        "OurRTent": ("resnet50", "tent"),
        "OurCSource": ("convnext_large", "source"),
        "OurCTent": ("convnext_large", "tent"),
        "OurSSource": ("resnetrs420", "source"),
        "OurSNorm": ("resnetrs420", "norm"),
        "OurSTent": ("resnetrs420", "tent"),
    }
    acc_macros = {
        "OurRAccSource": ("resnet50", "source"),
        "OurRAccTent": ("resnet50", "tent"),
        "OurCAccSource": ("convnext_large", "source"),
        "OurCAccTent": ("convnext_large", "tent"),
        "OurSAccSource": ("resnetrs420", "source"),
        "OurSAccTent": ("resnetrs420", "tent"),
    }
    text = args.report.read_text(encoding="utf-8")
    for name, key in macros.items():
        value = errors.get(key)
        if value is None:
            continue
        text = re.sub(
            rf"\\newcommand{{\\{name}}}{{[^}}]*}}",
            rf"\\newcommand{{\\{name}}}{{{value:.1f}}}",
            text,
        )
    for name, key in acc_macros.items():
        value = accuracies.get(key)
        if value is None:
            continue
        text = re.sub(
            rf"\\newcommand{{\\{name}}}{{[^}}]*}}",
            rf"\\newcommand{{\\{name}}}{{{value:.1f}}}",
            text,
        )
    args.report.write_text(text, encoding="utf-8")
    filled = sum(key in errors for key in macros.values())
    filled += sum(key in accuracies for key in acc_macros.values())
    print(f"filled {filled} macros in {args.report}")


if __name__ == "__main__":
    main()
