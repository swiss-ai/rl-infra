#!/usr/bin/env python3
"""Build the trace part of an NTP mix: the RL run's own rollouts as SFT data, with the run's token ids.

Reads NeMo-RL's per-step rollout dump (`train_data_step<N>.jsonl` in the run's log directory, written with
`env.train_dump_text_only: false`; its rows carry `token_ids` and `token_loss_mask` padded to the batch's longest
sample, `input_lengths`, `rewards` and, from async GRPO, `task_name`, `prompt_idx` and the generating weight version).
Every kept rollout becomes one training sequence: the exact tokens the policy saw and wrote (no re-tokenization), with
loss weight w on the tokens the policy generated (NeMo-RL's token_loss_mask: output frames and <|wait|>) and 0 on the
system prompt, the prompt and tool results. That is the Apertus SFT trainer's convention: unshifted weights, position i
supervises token i.

Filters (all optional): reward at least --min-reward; answer finished (last token <|wait|>, else truncated); steps in
--steps; at most --max-per-prompt distinct rollouts per prompt (task, prompt index; else the prompt tokens); exact
duplicates dropped. A share of the prompts (--valid-prompts) is held out as validation, whole prompts at a time.

Output: <out>/<name>/train/tokens*, <out>/<name>/validation/tokens*, report.json (counts per task and filter).
Called by traces.sbatch (one CPU node); interleaved NTP rounds, docs/interleaved-ntp.md.
  python3 traces.py --dump <run log dir with train_data_step*.jsonl> --out <root> --name <name>
      [--min-reward 1.0] [--max-per-prompt 2] [--steps 1:100] [--loss-weight 1.0] [--valid-prompts 0.01]
"""
import argparse
import collections
import glob
import hashlib
import json
import multiprocessing as mp
import os
import re
import struct
import sys
import time

import numpy as np

HEADER = b"MMIDIDX\x00\x00"
CODES = {"int32": 4, "float32": 7}
WAIT_ID, BOS_ID = 12, 1
REWARD = re.compile(r'"rewards": \[?(-?[0-9.eE+-]+|NaN|Infinity|-Infinity)')


def one(value):
    """The dump writes every column of a row as a batch of one: [x]."""
    return value[0] if isinstance(value, list) and len(value) == 1 else value


def flat(value):
    """A token array of the dump: [[...]] (batch of one) or [...]."""
    return value[0] if value and isinstance(value[0], list) else value


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def write_index(path, dtype, lengths):
    lengths = np.asarray(lengths, dtype=np.int32)
    itemsize = np.dtype(dtype).itemsize
    pointers = np.zeros(len(lengths), dtype=np.int64)
    if len(lengths) > 1:
        np.cumsum(lengths[:-1].astype(np.int64) * itemsize, out=pointers[1:])
    with open(path, "wb") as f:
        f.write(HEADER)
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<B", CODES[np.dtype(dtype).name]))
        f.write(struct.pack("<Q", len(lengths)))
        f.write(struct.pack("<Q", len(lengths) + 1))
        f.write(lengths.tobytes(order="C"))
        f.write(pointers.tobytes(order="C"))
        f.write(np.arange(len(lengths) + 1, dtype=np.int64).tobytes(order="C"))


_JOB = {}


def _scan_file(path):
    """Rows of one step file that pass the per-row filters: (key, digest, tokens, mask, meta)."""
    j = _JOB
    step = int(re.search(r"train_data_step(\d+)\.jsonl$", path).group(1))
    kept, counts = [], collections.Counter()
    with open(path) as f:
        for line in f:
            counts["rows"] += 1
            m = REWARD.search(line)
            if m is not None and j["min_reward"] is not None:
                try:
                    if float(m.group(1)) < j["min_reward"]:
                        counts["reward_below"] += 1
                        continue
                except ValueError:
                    pass
            row = json.loads(line)
            reward = float(one(row["rewards"]))
            if j["min_reward"] is not None and not reward >= j["min_reward"]:
                counts["reward_below"] += 1
                continue
            if "token_ids" not in row or "token_loss_mask" not in row:
                raise SystemExit(f"{path}: rows have no token_ids/token_loss_mask; rerun RL with "
                                 "env.train_dump_text_only=false")
            n = int(one(row["input_lengths"]))
            tokens = np.asarray(flat(row["token_ids"])[:n], dtype=np.int32)
            mask = np.asarray(flat(row["token_loss_mask"])[:n], dtype=np.float32)
            if len(tokens) != n or not mask.any():
                counts["no_generated_tokens"] += 1
                continue
            # NeMo-RL appends the environment's last observation after the final answer (unmasked, outside any
            # envelope): the trace ends at the last generated token.
            end = len(mask) - int(np.argmax(mask[::-1] > 0))
            if end < len(tokens):
                counts["rollouts_with_trailing_tokens_cut"] += 1
                tokens, mask = tokens[:end], mask[:end]
            if j["drop_truncated"] and tokens[-1] != WAIT_ID:
                counts["truncated"] += 1
                continue
            if tokens[0] != BOS_ID:
                counts["no_bos"] += 1
                continue
            first = int(np.argmax(mask > 0))
            task = one(row.get("task_name")) or one(row.get("agent_ref")) or ""
            if isinstance(task, dict):  # Gym rows name their agent: {"type": ..., "name": ...}
                task = task.get("name", "")
            task = str(task)
            m = re.search(r"'name': '([^']+)'", task)  # the same, written as a Python repr
            if m:
                task = m.group(1)
            prompt_idx = one(row.get("prompt_idx"))
            if prompt_idx is not None and not isinstance(prompt_idx, list):
                key = f"{task}:{prompt_idx}"
            else:
                key = task + ":" + hashlib.md5(tokens[:first].tobytes()).hexdigest()
            digest = hashlib.md5(tokens.tobytes() + mask.tobytes()).hexdigest()
            kept.append((key, digest, tokens, mask, {"step": step, "task": task, "reward": reward}))
            counts["kept"] += 1
    return path, step, kept, counts


def write_split(prefix, items, loss_weight):
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    lengths = np.asarray([len(t) for _, _, t, _, _ in items], dtype=np.int32)
    with open(prefix + ".bin", "wb") as f:
        for _, _, t, _, _ in items:
            f.write(t.astype(np.int32).tobytes())
    with open(prefix + ".loss_weights.bin", "wb") as f:
        for _, _, _, m, _ in items:
            f.write((m * loss_weight).astype(np.float32).tobytes())
    write_index(prefix + ".idx", np.int32, lengths)
    write_index(prefix + ".loss_weights.idx", np.float32, lengths)
    return int(lengths.astype(np.int64).sum()), int(sum(int((m > 0).sum()) for _, _, _, m, _ in items))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True, nargs="+", help="folders holding train_data_step*.jsonl (searched deep)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--min-reward", default="1.0", help="keep rollouts with reward >= this; 'none' keeps all")
    ap.add_argument("--keep-truncated", action="store_true", help="keep answers that do not end with <|wait|>")
    ap.add_argument("--max-per-prompt", type=int, default=2, help="distinct rollouts per prompt (0: no limit)")
    ap.add_argument("--steps", default=None, help="first:last training steps to read (inclusive), e.g. 50:100")
    ap.add_argument("--loss-weight", type=float, default=1.0)
    ap.add_argument("--valid-prompts", type=float, default=0.01, help="share of prompts held out")
    ap.add_argument("--max-seq-len", type=int, default=0, help="drop rollouts longer than this (0: keep all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    files = sorted({p for d in args.dump for p in glob.glob(os.path.join(d, "**", "train_data_step*.jsonl"),
                                                             recursive=True)})
    if args.steps:
        a, b = (int(x) for x in args.steps.split(":"))
        files = [p for p in files if a <= int(re.search(r"step(\d+)\.jsonl$", p).group(1)) <= b]
    assert files, f"no train_data_step*.jsonl under {args.dump} (steps {args.steps})"
    args.min_reward = None if args.min_reward.lower() == "none" else float(args.min_reward)
    _JOB.update(min_reward=args.min_reward, drop_truncated=not args.keep_truncated)
    log(f"{len(files)} step files")
    counts = collections.Counter()
    rows = []
    with mp.get_context("fork").Pool(min(args.workers, len(files))) as pool:
        for path, step, kept, c in pool.imap_unordered(_scan_file, files):
            counts.update(c)
            rows.extend(kept)
    if args.max_seq_len:
        before = len(rows)
        rows = [r for r in rows if len(r[2]) <= args.max_seq_len]
        counts["too_long"] += before - len(rows)
    # Exact duplicates, then at most max_per_prompt per prompt (latest steps first: the most trained policy).
    seen, unique = set(), []
    for r in sorted(rows, key=lambda r: (-r[4]["step"], r[1])):
        if r[1] in seen:
            counts["duplicate"] += 1
            continue
        seen.add(r[1])
        unique.append(r)
    per_prompt = collections.defaultdict(list)
    for r in unique:
        per_prompt[r[0]].append(r)
    rng = np.random.default_rng(args.seed)
    prompts = sorted(per_prompt)
    held = set(rng.choice(len(prompts), size=int(round(len(prompts) * args.valid_prompts)), replace=False).tolist()) \
        if prompts and args.valid_prompts > 0 else set()
    split = {"train": [], "validation": []}
    for n, key in enumerate(prompts):
        items = per_prompt[key]
        if args.max_per_prompt:
            counts["over_prompt_cap"] += max(0, len(items) - args.max_per_prompt)
            items = items[:args.max_per_prompt]
        split["validation" if n in held else "train"].extend(items)
    out = os.path.join(args.out, args.name)
    report = {"dump": args.dump, "files": len(files), "steps": args.steps, "min_reward": args.min_reward,
              "drop_truncated": not args.keep_truncated, "max_per_prompt": args.max_per_prompt,
              "loss_weight": args.loss_weight, "counts": dict(counts), "prompts": len(prompts)}
    for name, items in split.items():
        if not items:
            continue
        items.sort(key=lambda r: (r[4]["task"], r[0], r[1]))
        tokens, supervised = write_split(os.path.join(out, name, "tokens"), items, args.loss_weight)
        tasks = collections.Counter(r[4]["task"] for r in items)
        report[name] = {"rollouts": len(items), "tokens": tokens, "supervised_tokens": supervised,
                        "tasks": dict(tasks), "prompts": len({r[0] for r in items})}
        log(f"{name}: {len(items):,} rollouts, {tokens:,} tokens ({supervised:,} supervised), tasks {dict(tasks)}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    log(f"counts {dict(counts)}; report {out}/report.json")
    if "train" not in report:
        raise SystemExit("no rollout passed the filters; see the counts above")


if __name__ == "__main__":
    sys.exit(main())
