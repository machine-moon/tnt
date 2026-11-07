#!/usr/bin/env python3
"""Poll GPU/CPU/RAM/disk and stop a guarded experiment before it harms the host."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path


def gpu_state() -> tuple[float, float, float, float, float]:
    query = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        output = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    values = output.splitlines()[0].split(",")
    if len(values) != 5:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    return tuple(float(value.strip()) for value in values)  # type: ignore[return-value]


def ram_available_gib() -> float:
    with Path("/proc/meminfo").open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def process_alive(pid: int | None) -> bool:
    if pid is None:
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--max-gpu-mem-mib", type=float, default=7600)
    parser.add_argument("--max-gpu-temp-c", type=float, default=86)
    parser.add_argument("--min-ram-gib", type=float, default=6)
    parser.add_argument("--min-disk-gib", type=float, default=15)
    parser.add_argument("--no-kill", action="store_true")
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    stopped = False
    with args.log.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "time",
                "gpu_util",
                "gpu_mem_mib",
                "gpu_total_mib",
                "gpu_temp_c",
                "gpu_power_w",
                "ram_available_gib",
                "disk_free_gib",
                "load1",
                "alert",
            ]
        )
        while process_alive(args.pid):
            util, mem, total, temp, power = gpu_state()
            ram = ram_available_gib()
            disk = shutil.disk_usage(args.log.parent).free / 1024**3
            load = os.getloadavg()[0]
            alerts = []
            if mem > args.max_gpu_mem_mib:
                alerts.append(f"gpu_mem={mem:.0f}MiB")
            if temp > args.max_gpu_temp_c:
                alerts.append(f"gpu_temp={temp:.0f}C")
            if ram < args.min_ram_gib:
                alerts.append(f"ram_available={ram:.1f}GiB")
            if disk < args.min_disk_gib:
                alerts.append(f"disk_free={disk:.1f}GiB")
            writer.writerow(
                [
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    f"{util:.0f}",
                    f"{mem:.0f}",
                    f"{total:.0f}",
                    f"{temp:.0f}",
                    f"{power:.0f}",
                    f"{ram:.1f}",
                    f"{disk:.1f}",
                    f"{load:.2f}",
                    ";".join(alerts),
                ]
            )
            handle.flush()
            if alerts:
                print(f"ALERT {' '.join(alerts)}", flush=True)
                if not args.no_kill and args.pid is not None:
                    try:
                        os.kill(args.pid, signal.SIGTERM)
                    except OSError:
                        pass
                    stopped = True
                    break
            time.sleep(max(args.interval, 0.5))
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
