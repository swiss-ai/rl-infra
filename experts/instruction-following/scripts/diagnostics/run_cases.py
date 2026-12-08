#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run four bounded context/packing cases sequentially in one existing Ray job."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


CASES = ("16k-pack32k", "32k-pack32k", "32k-pack16k", "32k-sdpa")
ROOT = Path(__file__).resolve().parents[5]
RUNNER = Path(os.environ.get(
    "IFGYM_SINGLE_CASE_RUNNER", ROOT / "rl-infra/experts/instruction-following/scripts/diagnostics/case_runner.py"
))
CLEANUP_RESERVE_SECONDS = int(os.environ.get("IFGYM_CLEANUP_RESERVE_SECONDS", "180"))
CLEANUP_TIMEOUT_SECONDS = int(os.environ.get("IFGYM_CLEANUP_TIMEOUT_SECONDS", "120"))
POLL_SECONDS = int(os.environ.get("IFGYM_CLEANUP_POLL_SECONDS", "5"))
CASE_TIMEOUT_SECONDS = int(os.environ.get("IFGYM_CASE_TIMEOUT_SECONDS", "900"))


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="base NeMo-RL config passed by the existing driver")
    parser.add_argument("--base-config", help="explicit base config override")
    parser.add_argument("--cache", default=os.environ.get("IFGYM_CASE_CACHE"))
    parser.add_argument("--output-dir", default=os.environ.get("IFGYM_CASE_OUTPUT_DIR"))
    args, overrides = parser.parse_known_args()
    args.base_config = args.base_config or os.environ.get("IFGYM_BASE_CONFIG") or args.config
    if not args.base_config or not args.cache or not args.output_dir:
        parser.error("set --config/IFGYM_BASE_CONFIG, --cache/IFGYM_CASE_CACHE, and --output-dir/IFGYM_CASE_OUTPUT_DIR")
    return args, overrides


def job_end_epoch() -> int:
    value = os.environ.get("IFGYM_JOB_END_EPOCH") or os.environ.get("SLURM_JOB_END_TIME")
    if value and value.isdigit() and int(value) > 0:
        return int(value)

    context_path = os.environ.get("IFGYM_SLURM_CONTEXT_FILE")
    if not context_path:
        try:
            stdout_path = Path(os.readlink("/proc/self/fd/1"))
            if stdout_path.is_file():
                context_path = str(stdout_path.parent / "slurm-context.json")
        except OSError:
            pass
    if context_path:
        try:
            value = json.loads(Path(context_path).read_text(encoding="utf-8")).get("end_time")
            if isinstance(value, int) and value > 0:
                return value
        except (OSError, ValueError, TypeError):
            pass
    raise RuntimeError("missing authoritative Slurm end time; refusing an unbounded diagnostic run")


def gpu_resources_recovered() -> bool:
    # Connect to the existing head without initializing Torch or stopping Ray.
    probe = (
        "import ray; ray.init(address='auto', logging_level='ERROR'); "
        "available=ray.available_resources().get('GPU', 0.0); ray.shutdown(); "
        "print('ready' if abs(available-4.0)<1e-6 else available)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    if result.returncode or result.stdout.strip() != "ready":
        return False
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    return processes.returncode == 0 and not processes.stdout.strip()


def wait_for_cleanup() -> bool:
    deadline = time.monotonic() + CLEANUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if gpu_resources_recovered():
            return True
        time.sleep(POLL_SECONDS)
    return gpu_resources_recovered()


def main() -> int:
    args, overrides = parse_args()
    end_epoch = job_end_epoch()
    if CASE_TIMEOUT_SECONDS <= 0:
        raise RuntimeError("IFGYM_CASE_TIMEOUT_SECONDS must be positive")
    cache = Path(args.cache).resolve()
    output_root = Path(args.output_dir).resolve()
    base_config = Path(args.base_config).resolve()
    if not cache.parent.is_dir():
        raise RuntimeError(f"cache parent directory missing: {cache.parent}")
    if not base_config.is_file():
        raise RuntimeError(f"base config missing: {base_config}")
    if not RUNNER.is_file():
        raise RuntimeError(f"single-case runner missing: {RUNNER}")

    output_root.mkdir(parents=True, exist_ok=True)
    summary = output_root / "summary.tsv"
    rows = ["case\tstatus\texit_code\tlog"]
    overall_status = 0

    for case_name in CASES:
        remaining = end_epoch - int(time.time()) - CLEANUP_RESERVE_SECONDS
        case_dir = output_root / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        log_path = case_dir / "case.log"
        if remaining <= 0:
            rows.append(f"{case_name}\tskipped-budget\t124\t{log_path}")
            overall_status = 124
            break

        command = [
            sys.executable, str(RUNNER), "--case", case_name,
            "--cache", str(cache), "--output-dir", str(case_dir),
            "--base-config", str(base_config), *overrides,
        ]
        case_timeout = min(remaining, CASE_TIMEOUT_SECONDS)
        with log_path.open("w", encoding="utf-8") as log:
            log.write(
                f"Starting {case_name}; remaining job budget {remaining}s; "
                f"case timeout {case_timeout}s\n"
            )
            log.flush()
            try:
                completed = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, timeout=case_timeout,
                    check=False,
                )
                code = completed.returncode
            except subprocess.TimeoutExpired:
                code = 124

        if code == 0:
            status = "passed"
        elif code in (124, 137):
            status = "timed-out"
            overall_status = 124
        else:
            status = "failed"
            overall_status = overall_status or code
        rows.append(f"{case_name}\t{status}\t{code}\t{log_path}")
        summary.write_text("\n".join(rows) + "\n", encoding="utf-8")

        if not wait_for_cleanup():
            rows.append(f"{case_name}\tcleanup-failed\t1\t{log_path}")
            summary.write_text("\n".join(rows) + "\n", encoding="utf-8")
            print(
                f"run_cases: Ray GPU resources did not recover to 4 with no compute PIDs after {case_name}; stopping",
                file=sys.stderr,
            )
            return 1
        if code in (124, 137) and end_epoch - int(time.time()) - CLEANUP_RESERVE_SECONDS <= 0:
            print(f"run_cases: job budget expired during {case_name}; stopping after cleanup", file=sys.stderr)
            break

    summary.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return overall_status


if __name__ == "__main__":
    raise SystemExit(main())
