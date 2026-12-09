"""Select a blind, seeded review set from saved IF-Gym model answers."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from random import Random

from ifgym.instructions.instructions_registry import get_instruction_metadata


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    semantic = args.cases / "semantic_cases.jsonl"
    quality = args.cases / "quality_cases.jsonl"
    by_turn = {row["turn_id"]: row for row in read_rows(quality)}
    by_constraint = defaultdict(deque)
    cases = sorted(read_rows(semantic), key=lambda row: row["id"])
    Random(args.seed).shuffle(cases)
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        for row in selected:
            quality_row = by_turn[row["turn_id"]]
            evidence = {key: row[key] for key in (
                "id", "turn_id", "task", "rendered_prompt", "answer", "constraint_id",
                "instruction_as_shown", "history", "candidate_finish_reason"
            )}
            evidence["rubric"] = get_instruction_metadata(row["constraint_id"]).rubric
            evidence["response_limits"] = quality_row["response_limits"]
            evidence["quality_history"] = quality_row["quality_history"]
            handle.write(json.dumps(evidence, ensure_ascii=False) + "\n")

    receipt = {
        "turns": len(selected),
        "seed": args.seed,
        "constraints": dict(Counter(row["constraint_id"] for row in selected)),
        "sources": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (semantic, quality)},
    }
    args.out.with_suffix(".manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
