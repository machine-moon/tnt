"""Kept so old commands still work: same as ``python scripts/plan.py --model levit [options]``."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

if "--model" not in sys.argv:
    sys.argv[1:1] = ["--model", "levit"]
runpy.run_path(str(Path(__file__).with_name("plan.py")), run_name="__main__")
