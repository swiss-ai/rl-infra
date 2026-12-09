"""Checks a knowledge mix in the store and writes its task.yaml, the file experts/knowledge/base.yaml (or a dev file)
takes in `defaults` to train on it.

    python3 experts/knowledge/scripts/mix_task.py <mix folder> [--force]

A mix folder is what factuality-sft-data's `src.rl.tasks` writes: `tasks.json` ({"tasks": {task: prompts per step}}),
`train/<task>.jsonl`, `validation/<task>.jsonl` (NeMo Gym rows rendered with `--render-style apertus2`) and
`system_frame.json`. One task per file, so NeMo-RL logs reward_train-<task> and accuracy_validation-<task>; each step
takes every task's share (NeMo-RL patch 0028 with 0101), named after the file as NeMo-RL names a Gym dataset
(`train-<task>`).

task.yaml sets the prompts per step, the system frame (for rows without a conversation of their own; every row
here carries one, NeMo-RL patch 0100) and the data block. The checks stop at the first problem: rows of another
agent, rows without their native conversation, validation rows without split=validation, a task name NeMo-RL
would rename. Plain Python 3 (no packages): it runs on the login node; the folder's paths go into task.yaml as
they are, so run it on the mix's final folder.
"""
import argparse
import json
import os
import re
import sys

# NeMo-RL's own example: one batch from every task's dataloader per step (examples/custom_dataloader/).
CUSTOM_DATALOADER = "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
AGENT = "factuality_simple_agent"
TASK_NAME = re.compile(r"^[a-z0-9_]+$")


def say(*a):
    print(*a, file=sys.stderr)


def conversation(row):
    md = row["responses_create_params"].get("metadata") or {}
    kw = md.get("chat_template_kwargs") or "{}"
    if isinstance(kw, str):
        kw = json.loads(kw)
    return kw.get("apertus2_conversation")


def check_file(path, split, frame):
    assert os.path.getsize(path) > 0, "%s is empty" % path
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    agents = {r["agent_ref"]["name"] for r in rows}
    assert agents == {AGENT}, "%s: agents %s, not %s" % (path, agents, AGENT)
    roles = {tuple(m["role"] for m in r["responses_create_params"]["input"]) for r in rows}
    assert roles == {("user",)}, "%s: not apertus2 rows (message roles %s)" % (path, roles)
    convs = [conversation(r) for r in rows]
    missing = sum(c is None for c in convs)
    assert not missing, "%s: %d rows without their native conversation (rebuild them with src.rl.rows)" % (path, missing)
    if split == "validation":
        assert all(r.get("split") == "validation" for r in rows), "%s: validation rows need split=validation" % path
    levels = sorted({(c.get("system") or {}).get("thinking") or frame["thinking"] for c in convs})
    return len(rows), sum(bool(r.get("documents")) for r in rows), levels


def build(mix):
    mix = os.path.realpath(mix)
    frame_path = os.path.join(mix, "system_frame.json")
    frame = json.load(open(frame_path))
    assert {"identity", "thinking"} <= set(frame), "%s lacks identity/thinking: %s" % (frame_path, frame)
    tasks = json.load(open(os.path.join(mix, "tasks.json")))["tasks"]
    files = {"train": {}, "validation": {}}
    for t, n in tasks.items():
        assert TASK_NAME.match(t), "task name %r: lower-case letters, digits and _ only (NeMo-RL names the dataset after it)" % t
        assert isinstance(n, int) and n > 0, "task %s: %r prompts per step" % (t, n)
        for split in files:
            path = os.path.join(mix, split, t + ".jsonl")
            assert os.path.exists(path), "%s is missing" % path
            rows, grounded, levels = check_file(path, split, frame)
            share = ", %d prompts per step" % n if split == "train" else ""
            say("[mix] %s/%s: %d rows (%d grounded), thinking %s%s" % (split, t, rows, grounded, ",".join(levels), share))
            files[split][t] = path
    prompts = sum(tasks.values())
    lines = [
        "# The mix %s: written by rl-infra's experts/knowledge/scripts/mix_task.py from its tasks.json. Do not edit;" % mix,
        "# run the script again after the mix changes. Taken by experts/knowledge/base.yaml (or a dev file) in `defaults`.",
        "grpo:",
        "  num_prompts_per_step: %d" % prompts,
        "policy:",
        "  generation:",
        "    # For rows without a native conversation of their own (every row of this mix has one).",
        "    system_prompt_file: %s" % frame_path,
        "data:",
        "  _override_: true",
        "  max_input_seq_length: null",
        "  shuffle: true",
        "  num_workers: 0",
        "  use_multiple_dataloader: true",
        "  custom_dataloader: %s" % CUSTOM_DATALOADER,
        "  # Prompts per step from each task, named <folder>-<file> of its train file; they add up to %d." % prompts,
        "  num_prompts_per_dataloader:",
    ] + ["    train-%s: %d" % (t, n) for t, n in tasks.items()] + ["  train:"] + [
        "    - data_path: %s" % p for p in files["train"].values()] + ["  validation:"] + [
        "    - data_path: %s" % p for p in files["validation"].values()] + [
        "  default:",
        "    dataset_name: NemoGymDataset",
        "    env_name: nemo_gym",
        "    prompt_file: null",
        "    system_prompt_file: null",
        "    processor: nemo_gym_data_processor",
    ]
    return prompts, "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mix", help="the mix folder (tasks.json, train/, validation/, system_frame.json)")
    ap.add_argument("--force", action="store_true", help="replace an existing task.yaml")
    a = ap.parse_args(argv)
    out = os.path.join(os.path.realpath(a.mix), "task.yaml")
    if os.path.exists(out) and not a.force:
        raise SystemExit("ERROR: %s exists; --force replaces it" % out)
    try:
        prompts, text = build(a.mix)
    except (AssertionError, FileNotFoundError, KeyError) as e:
        raise SystemExit("ERROR: %s" % e)
    with open(out, "w") as f:
        f.write(text)
    say("[mix] %d prompts per step -> %s" % (prompts, out))


if __name__ == "__main__":
    main()
