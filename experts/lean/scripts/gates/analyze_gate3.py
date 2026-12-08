#!/usr/bin/env python3
"""Analyze Gate #3 per-sequence IS & KL divergence diagnostics (NRL_GATE3_DIAG_DIR).

Reads all ``rank_*.jsonl`` files emitted by Patch 0073 when ``NRL_GATE3_DIAG_DIR`` is set
and prints stratified statistics by response length (<8K, 8K-16K, 16K-32K) so we can
decide quantitatively between:
  - "tis" ([0, 2.0]) vs. "icepop" ([0.5, 2.0])
  - in_flight_weight_updates: true vs. false
  - max_trajectory_age_steps: 2 vs. 1
  - fp32_lm_head: false vs. true

Usage:
    python3 experts/lean/scripts/gates/analyze_gate3.py <log_dir>/gate3_diag
"""

from __future__ import annotations

import glob
import json
import os
import statistics
import sys


def _bucket(toks: int) -> str:
    if toks < 8192:
        return "<8K"
    if toks < 16384:
        return "8K-16K"
    return "16K-32K"


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <gate3_diag_dir>", file=sys.stderr)
        sys.exit(2)
    diag_dir = sys.argv[1]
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

    for label in ("ALL", "<8K", "8K-16K", "16K-32K"):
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


if __name__ == "__main__":
    main()
