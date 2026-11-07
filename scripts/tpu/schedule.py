"""Per-host experiment scheduler for the TPU weather sweep.

Runs ON a TPU host. The 120-job sweep (2 methods x 3 seeds x 4 corruptions x
5 severities) is split across hosts by round-robin; each host keeps one job
running per local TPU chip. Jobs are single (corruption, severity) cells, so a
crashed job costs one cell, not a whole run.

Usage:
    python scripts/tpu/schedule.py --host-index 0
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

METHODS = ("source", "tent")
SEEDS = (46, 67, 1101)
CORRUPTIONS = ("snow", "frost", "fog", "brightness")
SEVERITIES = (1, 2, 3, 4, 5)
MIN_FREE_BYTES = 10 << 30  # refuse new jobs below 10 GiB free disk
JOB_TIMEOUT_SECONDS = 3 * 60 * 60
MAX_ATTEMPTS = 2

Job = tuple[str, int, str, int]


def all_jobs() -> list[Job]:
    return [
        (method, seed, corruption, severity)
        for method in METHODS
        for seed in SEEDS
        for corruption in CORRUPTIONS
        for severity in SEVERITIES
    ]


def job_dir(runs_dir: Path, job: Job) -> Path:
    method, seed, corruption, severity = job
    return runs_dir / f"imagenet-c_weather_{method}_seed{seed}_{corruption}_{severity}"


def _pop(queue: deque[Job]) -> Job | None:
    """Atomically claim the next job; ``None`` once the queue is drained."""
    try:
        return queue.popleft()
    except IndexError:
        return None


def run_job(job: Job, *, args: argparse.Namespace, slot: int) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "tnt_pytorch",
        "eval",
        "--config",
        str(args.config),
        "--method",
        job[0],
        "--seed",
        str(job[1]),
        "--corruption",
        job[2],
        "--severity",
        str(job[3]),
        "--data-root",
        str(args.data_root),
        "--device",
        args.device_template.format(slot=slot),
        "--output-dir",
        str(args.runs_dir),
        "--overwrite",
    ]
    environment = {
        **_base_env(),
        "TORCH_TPU_DEFER_AND_FUSE": "1",  # fused eager regions: faster, less HBM
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "1",  # share compiled graphs across this host
        "TPU_VISIBLE_DEVICES": str(slot),  # one chip per process; device is plain "tpu"
        "HF_HOME": str(args.hf_home),
    }
    started = time.time()
    try:
        completed = subprocess.run(
            command,
            cwd=args.project,
            env=environment,
            capture_output=True,
            text=True,
            timeout=JOB_TIMEOUT_SECONDS,
        )
        ok, returncode, tail = completed.returncode == 0, completed.returncode, _tail(completed)
    except subprocess.TimeoutExpired as error:
        ok, returncode, tail = False, -9, [f"timeout after {JOB_TIMEOUT_SECONDS}s: {error}"]
    return {
        "job": list(job),
        "slot": slot,
        "ok": ok,
        "returncode": returncode,
        "seconds": round(time.time() - started, 1),
        "tail": tail,
        "timestamp": int(time.time()),
    }


def _tail(completed: subprocess.CompletedProcess[str]) -> list[str]:
    return (completed.stdout + completed.stderr).strip().splitlines()[-12:]


def _base_env() -> dict[str, str]:
    keep = ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")
    return {key: value for key, value in os.environ.items() if key in keep}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-index", type=int, required=True, help="this host's 0-based index")
    parser.add_argument("--hosts", type=int, default=4)
    parser.add_argument("--chips", type=int, default=4, help="local TPU chips = concurrent jobs")
    parser.add_argument("--config", type=Path, default=Path("cfgs/convnextv2_huge_weather.yaml"))
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="checkout root on this host")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/tpu/jobs"))
    parser.add_argument("--data-root", type=Path, default=Path("~/imagenet-c").expanduser())
    parser.add_argument("--hf-home", type=Path, default=Path("~/.cache/huggingface").expanduser())
    parser.add_argument(
        "--device-template",
        default="tpu",
        help="device per slot; each process sees one chip via TPU_VISIBLE_DEVICES",
    )
    args = parser.parse_args()

    runs_dir = (args.project / args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    status_path = runs_dir.parent / f"status_host{args.host_index}.jsonl"

    queue = deque(job for job in all_jobs()[args.host_index :: args.hosts] if not _done(runs_dir, job))
    total = len(queue)
    finished = itertools.count(1)
    print(f"host {args.host_index}: {total} jobs to run on {args.chips} chips", flush=True)

    def worker(slot: int) -> None:
        while True:
            if shutil.disk_usage(runs_dir).free < MIN_FREE_BYTES:
                _log(status_path, {"event": "disk_low", "slot": slot})
                return
            job = _pop(queue)
            if job is None:
                return
            for attempt in range(1, MAX_ATTEMPTS + 1):
                record = run_job(job, args=args, slot=slot)
                record["attempt"] = attempt
                _log(status_path, record)
                print(f"[slot {slot}] {job} ok={record['ok']} {record['seconds']}s", flush=True)
                if record["ok"] or attempt == MAX_ATTEMPTS:
                    break
            print(f"host {args.host_index}: {next(finished)}/{total} jobs finished", flush=True)

    with ThreadPoolExecutor(max_workers=args.chips) as pool:
        list(pool.map(worker, range(args.chips)))

    missing = [job for job in all_jobs()[args.host_index :: args.hosts] if not _done(runs_dir, job)]
    if missing:
        print(f"host {args.host_index}: {len(missing)} jobs NOT completed: {missing}", flush=True)
        return 1
    print(f"host {args.host_index}: all jobs completed", flush=True)
    return 0


def _done(runs_dir: Path, job: Job) -> bool:
    return (job_dir(runs_dir, job) / "results.json").is_file()


def _log(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
