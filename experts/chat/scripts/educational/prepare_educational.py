#!/usr/bin/env python3
"""Prepare English multi-turn educational learner simulation specs (v1: User Sim general_educational).

Pairs topics (math problems from ``dmacjam/eduardoRL-transfer-dataset`` + open subjects from
NVIDIA User Sim's ``general_educational``) with personas from ``nvidia/Nemotron-Personas-USA``
(or a local JSONL/Parquet file), computes OCEAN behavioral profiles and learner system prompts
(English-only in v1), and optionally decontaminates ``problem`` and ``transfer_problem`` against
``sft-data-apertus2``'s gathered evaluation benchmark prompt sets (``general`` and ``stem``).

Outputs ``{train,val}_specs.jsonl`` to ``out_dir``. Run ``make_openers.py`` next to generate
the gated opening user turn and write the final ``ResponseDataset`` JSONL files.

Example (login node):
    python3.12 experts/chat/scripts/educational/prepare_educational.py \
        ${RL_DATA_DIR}/chat-rl/educational \
        --sft-data-dir ../sft-data-apertus2 \
        --benchmarks-root /path/to/benchmarks_apertus2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

from behavioral import (
    DEFAULT_LANGUAGE,
    DEFAULT_LOCALE,
    build_student_persona,
    compute_behavioral_profile,
    compute_disclosure_style,
    compute_user_interaction_style,
    ensure_ocean_traits,
    format_behavioral_profile_for_prompt,
    format_disclosure_instructions,
    format_interaction_style_instructions,
    format_persona_for_prompt,
    language_instruction,
    persona_display_name,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = SCRIPT_DIR / "prompts"
SUBJECTS_PATH = SCRIPT_DIR / "subjects_en_US.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_table(path_or_repo: str, split: str, limit: int | None = None) -> list[dict[str, Any]]:
    p = Path(path_or_repo)
    if p.exists():
        if p.suffix == ".jsonl":
            rows = _load_jsonl(p)
        elif p.suffix == ".json":
            rows = json.loads(p.read_text(encoding="utf-8"))
        elif p.suffix == ".parquet":
            import pyarrow.parquet as pq

            rows = pq.read_table(p).to_pylist()
        else:
            raise ValueError(f"Unsupported local dataset format: {p}")
        return rows[:limit] if limit is not None else rows

    from datasets import load_dataset

    ds = load_dataset(path_or_repo, split=split, streaming=limit is not None)
    if limit is not None:
        return [dict(row) for _, row in zip(range(limit), ds)]
    return [dict(row) for row in ds]


def _maybe_decontaminate(
    problems: list[dict[str, Any]],
    *,
    sft_data_dir: Path | None,
    benchmarks_root: Path | None,
    benchmark_names: list[str],
    skip_decon: bool,
) -> tuple[list[dict[str, Any]], int]:
    """Drop problems whose ``problem`` or ``transfer_problem`` matches Apertus 2 eval benchmarks."""
    if skip_decon:
        print("WARNING: --skip-decon set; skipping benchmark decontamination.", file=sys.stderr)
        return problems, 0
    if sft_data_dir is None or benchmarks_root is None:
        raise SystemExit(
            "ERROR: Pass --sft-data-dir and --benchmarks-root to decontaminate against "
            "benchmarks/{general,stem}.yaml (or pass --skip-decon only for local smoke tests)."
        )

    src = sft_data_dir / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from sft_data import decon  # type: ignore[import-not-found]

    # Accept either .../benchmarks_apertus2 directly or SFT_DATA_ROOT containing benchmarks_apertus2/.
    search_root = benchmarks_root.resolve()
    if not any(search_root.glob(f"{benchmark_names[0]}_v*")) and (search_root / "benchmarks_apertus2").is_dir():
        search_root = search_root / "benchmarks_apertus2"

    def _version_num(path: Path, prefix: str) -> int:
        m = re.fullmatch(re.escape(prefix) + r"_v(\d+)", path.name)
        return int(m.group(1)) if m else -1

    prompt_sets: list[Path] = []
    for name in benchmark_names:
        candidates = [
            p for p in search_root.glob(f"{name}_v*") if p.is_dir() and _version_num(p, name) >= 0
        ]
        if not candidates:
            raise SystemExit(f"ERROR: No gathered prompt set matching {name}_v* in {search_root}")
        candidates.sort(key=lambda p: _version_num(p, name))
        prompt_sets.append(candidates[-1])

    sft_root = search_root.parent
    rel_names = [f"{search_root.name}/{p.name}" for p in prompt_sets]
    prev_root = os.environ.get("SFT_DATA_ROOT")
    os.environ["SFT_DATA_ROOT"] = str(sft_root)
    try:
        index = decon.load(rel_names)
    finally:
        if prev_root is None:
            os.environ.pop("SFT_DATA_ROOT", None)
        else:
            os.environ["SFT_DATA_ROOT"] = prev_root

    # Batch-convert all problem + transfer_problem strings into decon units once (fast Rust batch encode).
    flat_texts: list[str] = []
    row_spans: list[tuple[int, int]] = []
    for row in problems:
        start = len(flat_texts)
        for key in ("problem", "transfer_problem"):
            val = str(row.get(key) or "").strip()
            if val:
                flat_texts.append(val)
        row_spans.append((start, len(flat_texts)))

    flat_units = decon.units(flat_texts) if flat_texts else []
    kept: list[dict[str, Any]] = []
    dropped = 0
    for row, (start, stop) in zip(problems, row_spans):
        if any(index.match(flat_units[i]) is not None for i in range(start, stop)):
            dropped += 1
        else:
            kept.append(row)
    print(f"Decontamination ({', '.join(rel_names)}): kept {len(kept)}, dropped {dropped}")
    return kept, dropped


def _row_seed(key: str, base_seed: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_spec_row(
    *,
    kind: str,
    persona_raw: dict[str, Any],
    topic: dict[str, Any],
    prompt_problem: str,
    prompt_subject: str,
    incremental_ratio: float,
    seed: int,
    row_id: str,
) -> dict[str, Any]:
    learner_stage = str(topic.get("learner_stage") or "").strip()
    if learner_stage:
        effective_persona_raw = build_student_persona(
            stage=learner_stage,
            age_range=topic.get("learner_age_range"),
            seed=seed,
            row_id=row_id,
        )
    else:
        effective_persona_raw = persona_raw

    persona = ensure_ocean_traits(effective_persona_raw, seed=seed)
    profile = compute_behavioral_profile(persona)
    interaction_style = compute_user_interaction_style(profile)
    disclosure_style = compute_disclosure_style(
        persona_seed=_row_seed(row_id, seed),
        incremental_ratio=incremental_ratio,
    )
    persona_text = format_persona_for_prompt(persona, seed=seed)
    persona_name = persona_display_name(persona)

    fields = dict(
        language_instruction=language_instruction(),
        persona=persona_text,
        behavioral_instructions=format_behavioral_profile_for_prompt(profile),
        disclosure_instructions=format_disclosure_instructions(disclosure_style),
        interaction_style_instructions=format_interaction_style_instructions(interaction_style),
    )
    if kind == "problem":
        problem_text = str(topic["problem"]).strip()
        learner_system = prompt_problem.format(**fields, problem=problem_text)
        subject_text = ""
        answer_text = str(topic["answer"]).strip() if topic.get("answer") is not None else ""
    elif kind == "subject":
        subject_text = str(topic.get("description") or topic.get("type") or "").strip()
        learner_system = prompt_subject.format(**fields, subject=subject_text)
        problem_text = ""
        ref_val = topic.get("reference")
        answer_text = str(ref_val).strip() if ref_val is not None and str(ref_val).strip() else ""
    else:
        raise ValueError(f"Unknown kind: {kind!r}")

    learner_context = str(topic.get("learner_context") or "").strip()
    if learner_context:
        learner_system = f"{learner_system}\n\n{learner_context}"

    # Emit concrete JSON types ("" for unset strings, -1.0 for unset floats) rather than null so
    # HuggingFace datasets / PyArrow never infers a `null` column type on chunk 1 and fails casting
    # later chunks ("TypeError: Couldn't cast array of type string to null").
    return {
        "row_id": row_id,
        "kind": kind,
        "locale": DEFAULT_LOCALE,
        "language": DEFAULT_LANGUAGE,
        "problem": problem_text,
        "answer": answer_text,
        "problem_source": str(topic.get("source") or ("eduardo" if kind == "problem" else "")),
        "learner_stage": learner_stage,
        "transfer_problem": (
            str(topic["transfer_problem"]).strip()
            if kind == "problem" and topic.get("transfer_problem") is not None
            else ""
        ),
        "transfer_answer": (
            str(topic["transfer_answer"]).strip()
            if kind == "problem" and topic.get("transfer_answer") is not None
            else ""
        ),
        "pre_solve_rate": (
            float(topic["pre_solve_rate"])
            if kind == "problem" and topic.get("pre_solve_rate") is not None
            else -1.0
        ),
        "pre_solve_rate_transfer_problem": (
            float(topic["pre_solve_rate_transfer_problem"])
            if kind == "problem" and topic.get("pre_solve_rate_transfer_problem") is not None
            else -1.0
        ),
        "subject": subject_text,
        "subject_type": str(topic.get("type") or "") if kind == "subject" else "",
        "subject_domain": str(topic.get("domain") or topic.get("source") or "") if kind == "subject" else "",
        "persona_name": persona_name,
        "persona_text": persona_text,
        "learner_system": learner_system,
        "interaction_style": interaction_style,
        "disclosure_style": disclosure_style,
        "patience": profile["patience"],
    }


def _sample_by_stage(
    items: list[dict[str, Any]],
    n_rows: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample ``n_rows`` balanced evenly across ``learner_stage`` buckets."""
    if not items or n_rows <= 0:
        return []
    by_stage: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        st = str(item.get("learner_stage") or "default")
        by_stage.setdefault(st, []).append(item)
    stages = sorted(by_stage)
    for st in stages:
        rng.shuffle(by_stage[st])
    cursors: dict[str, int] = {st: 0 for st in stages}
    out: list[dict[str, Any]] = []
    for i in range(n_rows):
        st = stages[i % len(stages)]
        pool = by_stage[st]
        pos = cursors[st]
        if pos > 0 and pos % len(pool) == 0:
            rng.shuffle(pool)
        out.append(pool[pos % len(pool)])
        cursors[st] = pos + 1
    return out


def _sample_subjects(
    subjects: list[dict[str, Any]],
    n_subject: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample ``n_subject`` topics evenly across domains (and section vs concept where present)."""
    if not subjects or n_subject <= 0:
        return []
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for s in subjects:
        dom = str(s.get("domain") or s.get("source") or "default")
        by_domain.setdefault(dom, []).append(s)

    domain_streams: dict[str, list[list[dict[str, Any]]]] = {}
    for dom, items in by_domain.items():
        secs = [x for x in items if x.get("granularity") == "section"]
        cons = [x for x in items if x.get("granularity") == "concept"]
        if secs and cons:
            rng.shuffle(secs)
            rng.shuffle(cons)
            domain_streams[dom] = [secs, cons]
        else:
            shuffled = list(items)
            rng.shuffle(shuffled)
            domain_streams[dom] = [shuffled]

    domains = sorted(domain_streams)
    rng.shuffle(domains)
    cursors: dict[tuple[str, int], int] = {}
    dom_sub_idx: dict[str, int] = {d: 0 for d in domains}
    out: list[dict[str, Any]] = []
    for i in range(n_subject):
        dom = domains[i % len(domains)]
        sublists = domain_streams[dom]
        sidx = dom_sub_idx[dom] % len(sublists)
        dom_sub_idx[dom] += 1
        pool = sublists[sidx]
        key = (dom, sidx)
        pos = cursors.get(key, 0)
        if pos > 0 and pos % len(pool) == 0:
            rng.shuffle(pool)
        out.append(pool[pos % len(pool)])
        cursors[key] = pos + 1
    return out


def _build_split(
    *,
    split: str,
    problems: list[dict[str, Any]],
    subjects: list[dict[str, Any]],
    personas: list[dict[str, Any]],
    num_rows: int,
    problem_ratio: float,
    prompt_problem: str,
    prompt_subject: str,
    incremental_ratio: float,
    seed: int,
    mathfish_problems: list[dict[str, Any]] | None = None,
    mathfish_ratio: float = 0.0,
    curriculum_subjects: list[dict[str, Any]] | None = None,
    curriculum_subject_ratio: float = 0.0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    n_problem_total = int(round(num_rows * problem_ratio))
    n_mathfish = (
        int(round(num_rows * mathfish_ratio))
        if mathfish_problems and mathfish_ratio > 0
        else 0
    )
    n_eduardo = min(len(problems), max(0, n_problem_total - n_mathfish)) if problems else 0
    n_subject_total = max(0, num_rows - n_eduardo - n_mathfish) if (subjects or curriculum_subjects) else 0
    n_curriculum = (
        min(n_subject_total, int(round(num_rows * curriculum_subject_ratio)))
        if curriculum_subjects and curriculum_subject_ratio > 0
        else 0
    )
    n_subject = max(0, n_subject_total - n_curriculum) if subjects else 0

    chosen_problems = rng.sample(problems, n_eduardo) if n_eduardo < len(problems) else list(problems[:n_eduardo])
    rows: list[dict[str, Any]] = []
    for i, prob in enumerate(chosen_problems):
        persona = personas[rng.randrange(len(personas))]
        rows.append(
            build_spec_row(
                kind="problem",
                persona_raw=persona,
                topic=prob,
                prompt_problem=prompt_problem,
                prompt_subject=prompt_subject,
                incremental_ratio=incremental_ratio,
                seed=seed + i,
                row_id=f"{split}-problem-{i:06d}",
            )
        )
    if n_mathfish > 0 and mathfish_problems:
        chosen_mathfish = _sample_by_stage(mathfish_problems, n_mathfish, rng)
        for i, prob in enumerate(chosen_mathfish):
            persona = personas[rng.randrange(len(personas))]
            rows.append(
                build_spec_row(
                    kind="problem",
                    persona_raw=persona,
                    topic=prob,
                    prompt_problem=prompt_problem,
                    prompt_subject=prompt_subject,
                    incremental_ratio=incremental_ratio,
                    seed=seed + 50_000 + i,
                    row_id=f"{split}-mathfish-{i:06d}",
                )
            )
    chosen_subjects = _sample_subjects(subjects, n_subject, rng)
    for i, subj in enumerate(chosen_subjects):
        persona = personas[rng.randrange(len(personas))]
        rows.append(
            build_spec_row(
                kind="subject",
                persona_raw=persona,
                topic=subj,
                prompt_problem=prompt_problem,
                prompt_subject=prompt_subject,
                incremental_ratio=incremental_ratio,
                seed=seed + 100_000 + i,
                row_id=f"{split}-subject-{i:06d}",
            )
        )
    if n_curriculum > 0 and curriculum_subjects:
        chosen_curr = _sample_by_stage(curriculum_subjects, n_curriculum, rng)
        for i, subj in enumerate(chosen_curr):
            persona = personas[rng.randrange(len(personas))]
            rows.append(
                build_spec_row(
                    kind="subject",
                    persona_raw=persona,
                    topic=subj,
                    prompt_problem=prompt_problem,
                    prompt_subject=prompt_subject,
                    incremental_ratio=incremental_ratio,
                    seed=seed + 200_000 + i,
                    row_id=f"{split}-curriculum-{i:06d}",
                )
            )
    rng.shuffle(rows)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path, help="Output directory for {train,val}_specs.jsonl")
    parser.add_argument(
        "--problems-dataset",
        default="dmacjam/eduardoRL-transfer-dataset",
        help="HF repo or local JSONL/Parquet for math problems",
    )
    parser.add_argument(
        "--personas-dataset",
        default="nvidia/Nemotron-Personas-USA",
        help="HF repo or local JSONL/Parquet for personas",
    )
    parser.add_argument("--personas-limit", type=int, default=20_000, help="Max personas to stream/load")
    parser.add_argument("--subjects-file", type=Path, default=SUBJECTS_PATH)
    parser.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR)
    parser.add_argument("--train-rows", type=int, default=14_000, help="Total training rows (default 70%% textbook+general / 15%% Eduardo / 10%% Achieve-the-Core / 5%% Mathfish when --mathfish-dir is set)")
    parser.add_argument("--val-rows", type=int, default=400, help="Total validation rows")
    parser.add_argument("--problem-ratio", type=float, default=0.20, help="Total fraction of problem rows (Eduardo + Mathfish)")
    parser.add_argument(
        "--mathfish-dir",
        type=Path,
        default=None,
        help="Optional directory built by build_mathfish_data.py (loads mathfish_problems_{train,val}.jsonl and subjects_math_curriculum_en.json)",
    )
    parser.add_argument(
        "--mathfish-ratio",
        type=float,
        default=0.05,
        help="Fraction of total rows drawn from Mathfish problems when --mathfish-dir is provided (taken from --problem-ratio)",
    )
    parser.add_argument(
        "--curriculum-subject-ratio",
        type=float,
        default=0.10,
        help="Fraction of total rows drawn from Achieve-the-Core conceptual topics when --mathfish-dir is provided (0 to disable)",
    )
    parser.add_argument("--incremental-ratio", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-data-dir", type=Path, default=None, help="Path to sft-data-apertus2 repo for decon.py")
    parser.add_argument("--benchmarks-root", type=Path, default=None, help="Directory with gathered benchmarks_apertus2/*_v*")
    parser.add_argument("--decon-benchmarks", nargs="+", default=["general", "stem"])
    parser.add_argument("--skip-decon", action="store_true", help="Skip decontamination (local smoke tests only)")
    args = parser.parse_args()

    prompt_problem = (args.prompts_dir / "learner_system_problem.txt").read_text(encoding="utf-8").strip()
    prompt_subject = (args.prompts_dir / "learner_system_subject.txt").read_text(encoding="utf-8").strip()
    subjects = json.loads(args.subjects_file.read_text(encoding="utf-8"))

    train_problems = _load_table(args.problems_dataset, split="train")
    val_problems = _load_table(args.problems_dataset, split="test")
    train_problems, _ = _maybe_decontaminate(
        train_problems,
        sft_data_dir=args.sft_data_dir,
        benchmarks_root=args.benchmarks_root,
        benchmark_names=args.decon_benchmarks,
        skip_decon=args.skip_decon,
    )

    mathfish_train: list[dict[str, Any]] | None = None
    mathfish_val: list[dict[str, Any]] | None = None
    curriculum_subjects: list[dict[str, Any]] | None = None
    if args.mathfish_dir is not None:
        mf_train_path = args.mathfish_dir / "mathfish_problems_train.jsonl"
        mf_val_path = args.mathfish_dir / "mathfish_problems_val.jsonl"
        curr_path = args.mathfish_dir / "subjects_math_curriculum_en.json"
        if mf_train_path.exists():
            mathfish_train = _load_jsonl(mf_train_path)
            mathfish_train, _ = _maybe_decontaminate(
                mathfish_train,
                sft_data_dir=args.sft_data_dir,
                benchmarks_root=args.benchmarks_root,
                benchmark_names=args.decon_benchmarks,
                skip_decon=args.skip_decon,
            )
            mathfish_val = _load_jsonl(mf_val_path) if mf_val_path.exists() else mathfish_train
        if curr_path.exists() and args.curriculum_subject_ratio > 0:
            curriculum_subjects = json.loads(curr_path.read_text(encoding="utf-8"))
        if mathfish_train is None and curriculum_subjects is None:
            raise SystemExit(f"ERROR: No mathfish/curriculum files found in {args.mathfish_dir}")

    personas = _load_table(args.personas_dataset, split="train", limit=args.personas_limit)
    if not personas:
        raise SystemExit("ERROR: Loaded 0 personas.")

    # Hold out a disjoint slice of personas for validation so val tests unseen personas as well.
    rng = random.Random(args.seed)
    rng.shuffle(personas)
    val_persona_cut = max(1, min(len(personas) // 10, 1000))
    val_personas = personas[:val_persona_cut]
    train_personas = personas[val_persona_cut:] or personas

    mf_ratio = args.mathfish_ratio if mathfish_train else 0.0
    curr_ratio = args.curriculum_subject_ratio if curriculum_subjects else 0.0

    train_rows = _build_split(
        split="train",
        problems=train_problems,
        subjects=subjects,
        personas=train_personas,
        num_rows=args.train_rows,
        problem_ratio=args.problem_ratio,
        prompt_problem=prompt_problem,
        prompt_subject=prompt_subject,
        incremental_ratio=args.incremental_ratio,
        seed=args.seed,
        mathfish_problems=mathfish_train,
        mathfish_ratio=mf_ratio,
        curriculum_subjects=curriculum_subjects,
        curriculum_subject_ratio=curr_ratio,
    )
    val_rows = _build_split(
        split="val",
        problems=val_problems,
        subjects=subjects,
        personas=val_personas,
        num_rows=args.val_rows,
        problem_ratio=args.problem_ratio,
        prompt_problem=prompt_problem,
        prompt_subject=prompt_subject,
        incremental_ratio=args.incremental_ratio,
        seed=args.seed + 1,
        mathfish_problems=mathfish_val,
        mathfish_ratio=mf_ratio,
        curriculum_subjects=curriculum_subjects,
        curriculum_subject_ratio=curr_ratio,
    )

    _write_jsonl(args.out_dir / "train_specs.jsonl", train_rows)
    _write_jsonl(args.out_dir / "val_specs.jsonl", val_rows)
    print(f"Wrote {len(train_rows)} train specs and {len(val_rows)} val specs to {args.out_dir} (English en_US only)")


if __name__ == "__main__":
    main()
