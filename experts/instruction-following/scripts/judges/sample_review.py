"""Select a blind, seeded review set from saved IF-Gym model answers."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from random import Random

from ifgym.instructions.instructions_registry import get_instruction_metadata
from ifgym.instructions.response_limits import usable_response_limits


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--quality-only-count", type=int, default=0,
                        help="Add this many turns without an active semantic constraint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1 or args.quality_only_count < 0:
        parser.error("counts must be positive for semantic review and nonnegative for quality-only review")

    semantic = args.cases / "semantic_cases.jsonl"
    quality = args.cases / "quality_cases.jsonl"
    by_turn = {row["turn_id"]: row for row in read_rows(quality)}
    by_constraint = defaultdict(deque)
    cases = sorted(read_rows(semantic), key=lambda row: row["id"])
    rng = Random(args.seed)
    rng.shuffle(cases)
    for row in cases:
        by_constraint[row["constraint_id"]].append(row)

    groups = sorted(by_constraint.values(), key=len)
    selected, used = [], set()
    while len(selected) < args.count:
        before = len(selected)
        for group in groups:
            while group and group[0]["turn_id"] in used:
                group.popleft()
            if group:
                row = group.popleft()
                selected.append(row)
                used.add(row["turn_id"])
            if len(selected) == args.count:
                break
        if len(selected) == before:
            parser.error(f"Only {before} distinct turns with active semantic constraints are available")

    semantic_turns = {row["turn_id"] for row in cases}
    quality_only = sorted(set(by_turn) - semantic_turns)
    if len(quality_only) < args.quality_only_count:
        parser.error(f"Only {len(quality_only)} quality-only turns are available")
    selected.extend(by_turn[turn_id] for turn_id in rng.sample(quality_only, args.quality_only_count))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        for row in selected:
            quality_row = by_turn[row["turn_id"]]
            evidence = {key: row[key] for key in (
                "id", "turn_id", "task", "rendered_prompt", "answer", "constraint_id",
                "instruction_as_shown", "history", "candidate_finish_reason"
            ) if key in row}
            if "constraint_id" in row:
                evidence["rubric"] = get_instruction_metadata(row["constraint_id"]).rubric
            evidence["response_limits"] = usable_response_limits(
                quality_row["response_limits"], quality_row.get("active_constraints", ()),
            )
            evidence["quality_history"] = quality_row["quality_history"]
            handle.write(json.dumps(evidence, ensure_ascii=False) + "\n")

    receipt = {
        "turns": len(selected),
        "seed": args.seed,
        "constraints": dict(Counter(row["constraint_id"] for row in selected if "constraint_id" in row)),
        "quality_only_turns": args.quality_only_count,
        "sources": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (semantic, quality)},
    }
    args.out.with_suffix(".manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
