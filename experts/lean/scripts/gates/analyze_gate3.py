#!/usr/bin/env python3
"""Analyze Gate #3 per-sequence IS & KL divergence diagnostics and lite-vs.-cheap node-tier efficiency.

Reads all ``rank_*.jsonl`` files emitted by Patch 0073 when ``NRL_GATE3_DIAG_DIR`` is set
and prints stratified statistics by response length through 64K and above so we can
decide quantitatively between:
  - "tis" ([0, 2.0]) vs. "icepop" ([0.5, 2.0])
  - in_flight_weight_updates: true vs. false
  - max_trajectory_age_steps: 2 vs. 1
  - fp32_lm_head: false vs. true

Optionally also computes a disaggregated async GRPO throughput & node-hour comparison
between ``lite`` (12 nodes: 8 train + 4 vLLM) and ``cheap`` (16 nodes: 8 train + 8 vLLM)
from measured saturated 512x8 step timings (``--t-gen``, ``--t-train``, ``--t-refit``, ``--t-val``).

Usage:
    python3 experts/lean/scripts/gates/analyze_gate3.py <log_dir>/gate3_diag
    python3 experts/lean/scripts/gates/analyze_gate3.py <log_dir>/gate3_diag \
        --t-gen 2400 --t-train 900 --t-refit 45 --t-val 700
    python3 experts/lean/scripts/gates/analyze_gate3.py \
        --t-gen 2400 --t-train 900 --t-refit 45 --t-val 700
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from typing import Any


def _bucket(toks: int) -> str:
    if toks < 8192:
        return "<8K"
    if toks < 16384:
        return "8K-16K"
    if toks < 32768:
        return "16K-32K"
    if toks < 65536:
        return "32K-64K"
    return "64K+"


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def compare_node_tiers(
    t_gen_lite: float,
    t_train_lite: float,
    t_refit: float = 0.0,
    t_val_lite: float = 0.0,
    num_steps: int = 75,
    num_vals: int = 6,
    startup_sec: float = 600.0,
    lite_nodes: tuple[int, int] = (8, 4),
    cheap_nodes: tuple[int, int] = (8, 8),
) -> dict[str, Any]:
    """Compare disaggregated async GRPO wall-clock & node-hours for ``lite`` vs. ``cheap``.

    Assumes ``t_gen_lite`` and ``t_val_lite`` were measured on ``lite_nodes`` (at production
    batch saturation, e.g. 512x8) and scale inversely with vLLM node count when moving to
    ``cheap_nodes`` (while ``t_train`` is unchanged at fixed trainer node count).
    """
    if t_gen_lite <= 0 or t_train_lite <= 0:
        raise ValueError("t_gen_lite and t_train_lite must be positive")
    lite_train_n, lite_gen_n = lite_nodes
    cheap_train_n, cheap_gen_n = cheap_nodes
    gen_scale = float(lite_gen_n) / float(cheap_gen_n)
    train_scale = float(lite_train_n) / float(cheap_train_n)

    t_gen_cheap = t_gen_lite * gen_scale
    t_train_cheap = t_train_lite * train_scale
    t_val_cheap = t_val_lite * gen_scale

    # Steady-state async step overlaps generation and training; step 1 pays one non-overlapped fill.
    t_step_lite = max(t_gen_lite, t_train_lite) + t_refit
    t_step_cheap = max(t_gen_cheap, t_train_cheap) + t_refit

    fill_lite = min(t_gen_lite, t_train_lite)
    fill_cheap = min(t_gen_cheap, t_train_cheap)

    total_sec_lite = startup_sec + fill_lite + num_steps * t_step_lite + num_vals * t_val_lite
    total_sec_cheap = startup_sec + fill_cheap + num_steps * t_step_cheap + num_vals * t_val_cheap

    run_hours_lite = total_sec_lite / 3600.0
    run_hours_cheap = total_sec_cheap / 3600.0

    n_lite = lite_train_n + lite_gen_n
    n_cheap = cheap_train_n + cheap_gen_n
    node_hours_lite = n_lite * run_hours_lite
    node_hours_cheap = n_cheap * run_hours_cheap

    trainer_idle_lite = max(0.0, t_gen_lite - t_train_lite) / max(t_gen_lite, t_train_lite)
    trainer_idle_cheap = max(0.0, t_gen_cheap - t_train_cheap) / max(t_gen_cheap, t_train_cheap)

    speedup = run_hours_lite / run_hours_cheap
    node_hour_ratio = node_hours_cheap / node_hours_lite
    queue_wait_break_even_hours = run_hours_lite - run_hours_cheap

    return {
        "lite": {
            "nodes": n_lite,
            "t_gen_s": t_gen_lite,
            "t_train_s": t_train_lite,
            "t_step_s": t_step_lite,
            "trainer_idle_frac": trainer_idle_lite,
            "run_hours": run_hours_lite,
            "node_hours": node_hours_lite,
        },
        "cheap": {
            "nodes": n_cheap,
            "t_gen_s": t_gen_cheap,
            "t_train_s": t_train_cheap,
            "t_step_s": t_step_cheap,
            "trainer_idle_frac": trainer_idle_cheap,
            "run_hours": run_hours_cheap,
            "node_hours": node_hours_cheap,
        },
        "speedup": speedup,
        "node_hour_ratio": node_hour_ratio,
        "cheap_saves_node_hours": node_hours_cheap < node_hours_lite,
        "queue_wait_break_even_hours": queue_wait_break_even_hours,
        "num_steps": num_steps,
        "num_vals": num_vals,
    }


def _print_diag_table(diag_dir: str) -> None:
    files = sorted(glob.glob(os.path.join(diag_dir, "rank_*.jsonl")))
    if not files:
        print(f"No rank_*.jsonl files found in {diag_dir}", file=sys.stderr)
        sys.exit(1)

    rows: list[dict] = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    print(f"Loaded {len(rows)} sequence diagnostics from {len(files)} ranks\n")
    header = (
        f"{'Bucket':<10} {'N':>7} {'gen_kl_mean':>12} {'gen_kl_p95':>11} "
        f"{'oob_05_20':>10} {'gt2_frac':>10} {'lt05_frac':>10} {'p99_IS_med':>11} {'p99_IS_max':>11}"
    )
    print(header)
    print("-" * len(header))

    for label in ("ALL", "<8K", "8K-16K", "16K-32K", "32K-64K", "64K+"):
        sub = rows if label == "ALL" else [r for r in rows if _bucket(int(r["valid_toks"])) == label]
        if not sub:
            continue
        kls = [float(r["gen_kl_error"]) for r in sub]
        oobs = [float(r["is_oob_05_20"]) for r in sub]
        gt2 = [float(r["is_gt2"]) for r in sub]
        lt05 = [float(r["is_lt05"]) for r in sub]
        p99s = [float(r["is_p99"]) for r in sub]
        print(
            f"{label:<10} {len(sub):>7d} {statistics.mean(kls):>12.6f} {_pct(kls, 95):>11.6f} "
            f"{statistics.mean(oobs):>10.5f} {statistics.mean(gt2):>10.5f} "
            f"{statistics.mean(lt05):>10.5f} {statistics.median(p99s):>11.4f} {max(p99s):>11.4f}"
        )


def _print_tier_comparison(res: dict[str, Any]) -> None:
    print(
        f"\nNode-Tier Throughput & Efficiency Projection ({res['num_steps']} steps, {res['num_vals']} val evals)\n"
    )
    hdr = f"{'Tier':<12} {'Nodes':>6} {'T_gen(s)':>9} {'T_train(s)':>11} {'T_step(s)':>10} {'TrnIdle':>8} {'Run(h)':>8} {'Node-h':>9}"
    print(hdr)
    print("-" * len(hdr))
    for name in ("lite", "cheap"):
        d = res[name]
        print(
            f"{name:<12} {d['nodes']:>6d} {d['t_gen_s']:>9.1f} {d['t_train_s']:>11.1f} "
            f"{d['t_step_s']:>10.1f} {100.0 * d['trainer_idle_frac']:>7.1f}% "
            f"{d['run_hours']:>8.2f} {d['node_hours']:>9.1f}"
        )
    verdict = "CHEAP saves node-hours" if res["cheap_saves_node_hours"] else "LITE saves node-hours"
    print(
        f"\nSummary: cheap speedup = {res['speedup']:.2f}x | node-hour ratio (cheap/lite) = "
        f"{res['node_hour_ratio']:.2f}x ({verdict}) | queue-wait break-even = "
        f"{res['queue_wait_break_even_hours']:+.2f} h"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Gate #3 diagnostics and lite-vs.-cheap efficiency.")
    parser.add_argument("diag_dir", nargs="?", default=None, help="Directory containing rank_*.jsonl files")
    parser.add_argument("--t-gen", type=float, default=None, help="Measured lite generation time per step (s)")
    parser.add_argument("--t-train", type=float, default=None, help="Measured lite trainer time per step (s)")
    parser.add_argument("--t-refit", type=float, default=0.0, help="Measured refit time per step (s)")
    parser.add_argument("--t-val", type=float, default=0.0, help="Measured lite validation time per eval (s)")
    parser.add_argument("--steps", type=int, default=75, help="Total training steps to project (default: 75)")
    parser.add_argument("--val-evals", type=int, default=6, help="Validation evals in run (default: 6)")
    args = parser.parse_args()

    if args.diag_dir is None and (args.t_gen is None or args.t_train is None):
        parser.error("Provide <diag_dir> and/or both --t-gen and --t-train")

    if args.diag_dir is not None:
        _print_diag_table(args.diag_dir)

    if args.t_gen is not None or args.t_train is not None:
        if args.t_gen is None or args.t_train is None:
            parser.error("Both --t-gen and --t-train are required for node-tier comparison")
        res = compare_node_tiers(
            t_gen_lite=args.t_gen,
            t_train_lite=args.t_train,
            t_refit=args.t_refit,
            t_val_lite=args.t_val,
            num_steps=args.steps,
            num_vals=args.val_evals,
        )
        _print_tier_comparison(res)


if __name__ == "__main__":
    main()
