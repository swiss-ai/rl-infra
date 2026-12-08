#!/usr/bin/env python3
"""Apply confirmed Stage-2 decontamination drops to a training JSONL with backup + audit log."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True, help="Target training JSONL (updated in place after backup)")
    ap.add_argument("--judgments", type=Path, required=True, help="Stage-2 LLM judgments JSONL")
    ap.add_argument("--beq", type=Path, default=None, help="Optional BEq+ results JSONL for cross-check metadata")
    ap.add_argument("--out-dropped", type=Path, required=True, help="Output JSONL of dropped rows with audit metadata")
    ap.add_argument("--out-manifest", type=Path, required=True, help="Output JSON manifest keyed by train_uuid")
    ap.add_argument("--drop-labels", nargs="+", default=["EXACT_DUPLICATE", "NEAR_VARIANT"])
    args = ap.parse_args()

    by_pid = {}
    for line in args.judgments.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_pid[r["pair_id"]] = r

    beqs = {}
    if args.beq and args.beq.is_file():
        for line in args.beq.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                beqs[r["pair_id"]] = r

    drop_set = set(args.drop_labels)
    manifest: dict[str, dict] = {}
    for r in by_pid.values():
        if r.get("label") not in drop_set:
            continue
        uid = r["train_uuid"]
        entry = {
            "train_idx": r["train_idx"],
            "train_uuid": uid,
            "train_theorem_name": r["train_theorem_name"],
            "decontam_label": r["label"],
            "decontam_reason": r["reason"],
            "matched_minif2f": r["val_theorem_name"],
            "matched_split": r["val_split"],
            "channels": r.get("channels", []),
            "beq_status": beqs.get(r["pair_id"], {}).get("beq_status", "BEQ_NONE"),
        }
        if uid not in manifest or (manifest[uid]["decontam_label"] != "EXACT_DUPLICATE" and r["label"] == "EXACT_DUPLICATE"):
            manifest[uid] = entry

    args.out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    backup = args.train.with_suffix(".pre_decontam.jsonl")
    if not backup.exists():
        shutil.copy2(args.train, backup)

    src_rows = [json.loads(l) for l in backup.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept, dropped = [], []
    for r in src_rows:
        uid = r["uuid"]
        if uid in manifest:
            rec = dict(r)
            rec["decontam"] = manifest[uid]
            dropped.append(rec)
        else:
            kept.append(r)

    tmp = args.train.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(args.train)

    with args.out_dropped.open("w", encoding="utf-8") as f:
        for r in dropped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Filtered {len(src_rows)} -> {len(kept)} kept, {len(dropped)} dropped ({len(manifest)} manifest UUIDs)")


if __name__ == "__main__":
    main()
