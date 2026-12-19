#!/usr/bin/env python3
"""Build globally/EU-framed K-12 math problems and conceptual subjects from
``allenai/mathfish`` + ``allenai/achieve-the-core`` (both ODC-By 1.0).

Key design choices:
- **Zero US Common Core jargon exposed:** Achieve-the-Core standard IDs (e.g. ``6.RP.A.3``)
  are used strictly *under the hood* as a universal mathematics prerequisite graph and stripped
  from every learner/judge field.
- **Universal / European ISCED stage bands:** Grades 3-12 are mapped to three globally
  understood school stages (Primary ages 9-11, Lower secondary ages 12-14, Upper secondary
  ages 15-17). Grades K-2 (ages 5-7, picture/counting tasks) are skipped.
- **Prerequisite & boundary-aware prompting:** ``connections["progress from"]`` gives what
  the learner already knows, ``connections["progress to"]`` defines out-of-scope advanced
  methods (for realistic turn-2 pushback and judge scoring), and ``connections["related"]``
  provides optional turn 4-6 follow-up curiosity.
- **Strict text-only + non-classroom + optional metric-friendly filtering:** Drops problems
  referencing images, diagrams, tables, embedded iframes, classroom partners, or (by default)
  US imperial measurement conversions.

Outputs (written to ``out_dir``):
- ``mathfish_problems_train.jsonl`` — clean text-only K-12 math problems (from train split)
- ``mathfish_problems_val.jsonl``   — clean text-only K-12 math problems (from dev split)
- ``subjects_math_curriculum_en.json`` — conceptual math subjects from Achieve-the-Core

Example:
    python3.12 experts/chat/scripts/educational/build_mathfish_data.py \
        ${RL_DATA_DIR}/chat-rl/educational/mathfish
"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ACHIEVE_BASE_URL = "https://huggingface.co/datasets/allenai/achieve-the-core/resolve/main"
MATHFISH_BASE_URL = "https://huggingface.co/datasets/allenai/mathfish/resolve/main"

# Universal / European ISCED 1-3 bands (grades K-2 are excluded as early picture/counting tasks).
STAGES: dict[str, dict[str, Any]] = {
    "primary": {
        "label": "primary school (ages 9-11)",
        "age_range": [9, 11],
        "education_level": "primary_school",
        "fallback_scope": "whole-number arithmetic, basic fractions and decimals, simple area/perimeter, concrete step-by-step reasoning",
        "fallback_out_of_scope": "algebraic equations with variables, negative numbers, formal proofs, trigonometry, or calculus",
    },
    "lower_secondary": {
        "label": "lower secondary school (ages 12-14)",
        "age_range": [12, 14],
        "education_level": "lower_secondary",
        "fallback_scope": "ratios, percentages, negative numbers, introductory linear equations, basic geometry and probability",
        "fallback_out_of_scope": "quadratic formula derivations, trigonometry, logarithms, matrices, or calculus",
    },
    "upper_secondary": {
        "label": "upper secondary school (ages 15-17)",
        "age_range": [15, 17],
        "education_level": "upper_secondary",
        "fallback_scope": "functions, polynomials, geometry, introductory trigonometry, statistics and probability",
        "fallback_out_of_scope": "university-level real analysis, multivariable calculus, or abstract linear algebra",
    },
}

_PRIMARY_GRADES = {"3", "4", "5", "grade-3", "grade-4", "grade-5", "3rd-grade", "4th-grade", "5th-grade"}
_LOWER_SEC_GRADES = {
    "6",
    "7",
    "8",
    "grade-6",
    "grade-7",
    "grade-8",
    "6th-grade",
    "7th-grade",
    "8th-grade",
    "acc-6",
    "acc-7",
    "acc-8",
}
_UPPER_SEC_GRADES = {
    "9",
    "10",
    "11",
    "12",
    "hs",
    "high-school",
    "algebra-1",
    "algebra-2",
    "geometry",
    "precalculus",
    "statistics",
    "math-1",
    "math-2",
    "math-3",
}
_SKIP_GRADES = {"k", "1", "2", "grade-k", "grade-1", "grade-2", "kindergarten", "1st-grade", "2nd-grade"}

# Regexes to strip US standard codes and placeholder tokens.
_CCSS_CODE_RE = re.compile(
    r"\b(?:CCSS\.MATH\.CONTENT\.)?(?:[K1-8]|HS[A-Z]?)\.[A-Z]{1,4}\.[A-Z](?:\.\d+[a-z]?)?\b"
    r"|\b[A-Z]-[A-Z]{1,4}\.[A-Z](?:\.\d+[a-z]?)?\b"
)
_LEADING_HEADER_RE = re.compile(
    r"^\s*(?:Task|Practice\s+Problems?|Problem(?:\s+\d+)?|Cool-?down|Warm-?up|Activity(?:\s+\d+)?|"
    r"Target\s+Task|Anchor\s+Problem|Lesson\s+Summary)\s*[:\-]?\s*\n+",
    re.IGNORECASE,
)

# Problem types in Mathfish that are classroom guides/group games rather than standalone problems.
_SKIP_ACTIVITY_TYPES = {
    "center",
    "lesson",
    "lesson activity",
    "lesson_activity",
    "activity",
    "teacher_guidance",
    "narrative",
    "synthesis",
    "launch",
}

# HTML tags indicating non-text visual/interactive dependencies (ignore tiny UI <svg> icons;
# actual math diagrams are already captured by `elements` or `_VISUAL_CUE_RE`).
_HTML_VISUAL_RE = re.compile(r"<\s*(?:img|iframe|table|canvas|video|audio|object|embed)\b", re.IGNORECASE)

# Text cues indicating missing figures, tables, applets, or classroom-group prompts.
_VISUAL_CUE_RE = re.compile(
    r"###|\[(?:image|table|figure|graph|diagram)"
    r"|\b(?:the\s+(?:following|given)\s+(?:graph|diagram|figure|image|picture|table|chart|plot|grid|map|drawing|model|sketch)"
    r"|(?:graph|diagram|figure|image|picture|table|chart|plot|grid|number\s+line)\s+(?:below|above|shown|at\s+the\s+(?:left|right))"
    r"|shown\s+(?:below|above|in\s+the\s+(?:figure|diagram|graph|picture|image|table))"
    r"|as\s+shown\b|in\s+the\s+(?:diagram|figure|picture|image|graph|grid)\b"
    r"|dot\s+plot|box\s+plot|scatter\s+plot|histogram|tape\s+diagram|double\s+number\s+line|hundreds\s+charts?"
    r"|desmos|geogebra|applet|click\s+on|drag\s+the|cut\s+out|fold\s+the\s+paper|card\s+sort|shade\s+the)\b",
    re.IGNORECASE,
)
_CLASSROOM_CUE_RE = re.compile(
    r"\b(?:with\s+(?:a|your)\s+partner|your\s+partner|with\s+your\s+(?:group|classmate|table)|classmates?"
    r"|small\s+group|be\s+prepared\s+to\s+(?:explain|share)|share\s+your\s+(?:thinking|reasoning|strategy)"
    r"|ask\s+your\s+teacher|your\s+teacher\s+will|poster|station|manipulatives?|sticky\s+notes?|index\s+cards?)\b",
    re.IGNORECASE,
)
_IMPERIAL_CUE_RE = re.compile(
    r"\b(?:inch(?:es)?|feet|foot|yards?|miles?|ounces?|fluid\s+ounces?|pounds?|lbs?|pints?|quarts?|gallons?|"
    r"cups?\s+of|fahrenheit|nickels?|dimes?|pennies|penny)\b",
    re.IGNORECASE,
)


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "apertus2-rl-infra/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode("utf-8")


def _load_jsonl_path_or_url(path: Path | None, default_url: str) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8") if path is not None else _fetch_text(default_url)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _load_json_path_or_url(path: Path | None, default_url: str) -> Any:
    raw = path.read_text(encoding="utf-8") if path is not None else _fetch_text(default_url)
    return json.loads(raw)


def clean_standard_text(text: str) -> str:
    """Clean a standard description and strip any embedded US CCSS codes."""
    t = _CCSS_CODE_RE.sub("", str(text or ""))
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([.,;:])", r"\1", t)
    return t


def stage_from_standard_id(std_id: str) -> str | None:
    """Map an Achieve-the-Core standard ID prefix to a universal ISCED stage."""
    sid = str(std_id or "").strip()
    if not sid:
        return None
    prefix = sid.split(".", 1)[0].lower()
    if prefix in _SKIP_GRADES:
        return None
    if prefix in _PRIMARY_GRADES:
        return "primary"
    if prefix in _LOWER_SEC_GRADES:
        return "lower_secondary"
    # HS standards use prefixes like A-CED, F-IF, G-CO, N-RN, S-ID, HS, M, N, A, F, G, S.
    if prefix in {"hs", "n", "a", "f", "g", "s", "m"} or re.fullmatch(r"[nafgs]-[a-z]{1,4}", prefix):
        return "upper_secondary"
    return None


def stage_from_metadata(grade_subject: str | None, standard_ids: list[str]) -> str | None:
    """Infer universal ISCED stage from Mathfish metadata or linked standard IDs."""
    gs = str(grade_subject or "").strip().lower().replace(" ", "-")
    if gs in _SKIP_GRADES:
        return None
    if gs in _PRIMARY_GRADES:
        return "primary"
    if gs in _LOWER_SEC_GRADES:
        return "lower_secondary"
    if gs in _UPPER_SEC_GRADES:
        return "upper_secondary"
    for sid in standard_ids:
        stage = stage_from_standard_id(sid)
        if stage is not None:
            return stage
    return None


def _domain_cat_map(domain_groups: dict[str, dict[str, Any]]) -> dict[str, str]:
    cat_to_name: dict[str, str] = {}
    for name, info in domain_groups.items():
        for cat in info.get("domain_cats", []):
            cat_to_name[str(cat).upper()] = str(name)
    return cat_to_name


def domain_from_standard_id(std_id: str, cat_to_name: dict[str, str]) -> str:
    """Resolve an Achieve-the-Core standard ID to a human-readable math domain name."""
    sid = str(std_id or "").strip()
    if not sid:
        return "Mathematics"
    parts = sid.split(".")
    if len(parts) >= 2 and parts[1].upper() in cat_to_name:
        return cat_to_name[parts[1].upper()]
    # HS prefixes like A-CED.A.1 -> "A", F-IF.B.4 -> "F", S-ID.A.1 -> "S".
    head = parts[0].split("-")[0].upper()
    if head in cat_to_name:
        return cat_to_name[head]
    return "Mathematics"


def _unique_clean_descs(
    std_ids: list[str],
    standards_by_id: dict[str, dict[str, Any]],
    *,
    limit: int = 2,
    max_chars: int = 220,
    exclude: set[str] | None = None,
) -> list[str]:
    seen: set[str] = set(exclude or ())
    out: list[str] = []
    for sid in std_ids:
        node = standards_by_id.get(sid)
        if not node:
            continue
        desc = clean_standard_text(node.get("description", ""))
        if not desc or desc.lower() in seen:
            continue
        if len(desc) > max_chars:
            desc = desc[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
        seen.add(desc.lower())
        out.append(desc)
        if len(out) >= limit:
            break
    return out


def build_learner_and_judge_context(
    *,
    stage: str,
    target_ids: list[str],
    standards_by_id: dict[str, dict[str, Any]],
    extra_prereq_ids: list[str] | None = None,
    extra_next_ids: list[str] | None = None,
) -> tuple[str, str]:
    """Return ``(learner_context, judge_reference)`` with zero US standard codes."""
    stage_label = STAGES[stage]["label"]

    target_descs = _unique_clean_descs(target_ids, standards_by_id, limit=2)
    target_seen = {d.lower() for d in target_descs}

    prereq_ids: list[str] = list(extra_prereq_ids or [])
    next_ids: list[str] = list(extra_next_ids or [])
    related_ids: list[str] = []
    for sid in target_ids:
        node = standards_by_id.get(sid)
        if not node:
            continue
        conns = node.get("connections") or {}
        prereq_ids.extend(conns.get("progress from") or [])
        next_ids.extend(conns.get("progress to") or [])
        related_ids.extend(conns.get("related") or [])

    prereq_descs = _unique_clean_descs(prereq_ids, standards_by_id, limit=2, exclude=target_seen)
    next_descs = _unique_clean_descs(
        next_ids,
        standards_by_id,
        limit=2,
        exclude=target_seen | {d.lower() for d in prereq_descs},
    )
    related_descs = _unique_clean_descs(
        related_ids,
        standards_by_id,
        limit=1,
        exclude=target_seen | {d.lower() for d in prereq_descs} | {d.lower() for d in next_descs},
    )

    learner_lines = [
        "<LEARNER_LEVEL>",
        f"School stage: {stage_label}.",
    ]
    if prereq_descs:
        learner_lines.append("What you already know: " + " | ".join(prereq_descs))
    if target_descs:
        learner_lines.append("What you are practicing now: " + " | ".join(target_descs))
    if next_descs:
        learner_lines.append(
            "What you have NOT learned yet (if the assistant uses these or higher-level methods, "
            "push back naturally and ask for an explanation using ideas at your level): "
            + " | ".join(next_descs)
        )
    else:
        learner_lines.append(
            "What you have NOT learned yet (if the assistant uses these or higher-level methods, "
            "push back naturally and ask for a simpler explanation): "
            + STAGES[stage]["fallback_out_of_scope"]
            + "."
        )
    if related_descs:
        learner_lines.append(
            "Optional follow-up once this clicks: you may ask how this connects to: " + related_descs[0]
        )
    learner_lines.append("</LEARNER_LEVEL>")

    judge_lines = [f"Target learner stage: {stage_label}."]
    if target_descs:
        judge_lines.append("Target skill: " + " | ".join(target_descs))
    else:
        judge_lines.append("Expected stage scope: " + STAGES[stage]["fallback_scope"] + ".")
    if prereq_descs:
        judge_lines.append("Expected prerequisites: " + " | ".join(prereq_descs))
    if next_descs:
        judge_lines.append(
            "Out-of-scope advanced methods (assistant should NOT rely on these): " + " | ".join(next_descs)
        )
    else:
        judge_lines.append(
            "Out-of-scope advanced methods (assistant should NOT rely on these): "
            + STAGES[stage]["fallback_out_of_scope"]
            + "."
        )
    return "\n".join(learner_lines), "\n".join(judge_lines)


def clean_problem_text(raw_text: str) -> str:
    text = _LEADING_HEADER_RE.sub("", str(raw_text or "").strip())
    text = text.replace(r"\boldcdot", r"\cdot")
    text = _CCSS_CODE_RE.sub("", text)
    # Collapse excessive blank lines while keeping paragraph/list structure readable.
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    cleaned = "\n".join(ln for ln in lines if ln)
    return cleaned.strip()


def filter_and_build_mathfish_problems(
    rows: list[dict[str, Any]],
    standards_by_id: dict[str, dict[str, Any]],
    cat_to_name: dict[str, str],
    *,
    drop_imperial: bool = True,
    require_standards: bool = True,
    min_chars: int = 40,
    max_chars: int = 1500,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Filter Mathfish rows to clean, globally framed text-only problems."""
    stats: Counter[str] = Counter()
    out: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for row in rows:
        meta = row.get("metadata") or {}
        act = str(meta.get("problem_activity_type") or "").strip().lower()
        if act in _SKIP_ACTIVITY_TYPES:
            stats["skip_activity_type"] += 1
            continue
        if row.get("elements"):
            stats["skip_elements"] += 1
            continue
        html = str(meta.get("problem_activity_html") or "")
        if html and _HTML_VISUAL_RE.search(html):
            stats["skip_html_visual"] += 1
            continue

        text = clean_problem_text(row.get("text", ""))
        if len(text) < min_chars or len(text) > max_chars:
            stats["skip_length"] += 1
            continue
        if _VISUAL_CUE_RE.search(text):
            stats["skip_visual_cue"] += 1
            continue
        if _CLASSROOM_CUE_RE.search(text):
            stats["skip_classroom_cue"] += 1
            continue
        if drop_imperial and _IMPERIAL_CUE_RE.search(text):
            stats["skip_imperial"] += 1
            continue

        norm_key = re.sub(r"\W+", " ", text.lower()).strip()
        if norm_key in seen_texts:
            stats["skip_duplicate"] += 1
            continue

        # Parse standards: list of [relation, std_id] pairs.
        raw_stds = row.get("standards") or []
        target_ids: list[str] = []
        prereq_ids: list[str] = []
        next_ids: list[str] = []
        all_ids: list[str] = []
        for entry in raw_stds:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                rel, sid = str(entry[0]).strip().lower(), str(entry[1]).strip()
            elif isinstance(entry, str):
                rel, sid = "addressing", entry.strip()
            else:
                continue
            if not sid:
                continue
            all_ids.append(sid)
            if rel in {"building on", "prerequisite"}:
                prereq_ids.append(sid)
            elif rel in {"building towards", "progress to"}:
                next_ids.append(sid)
            else:
                target_ids.append(sid)
        if not target_ids:
            target_ids = all_ids[:2]
        if require_standards and not any(sid in standards_by_id for sid in target_ids):
            stats["skip_no_standard"] += 1
            continue

        stage = stage_from_metadata(meta.get("grade / subject"), target_ids or all_ids)
        if stage is None:
            stats["skip_stage_k2_or_unknown"] += 1
            continue

        learner_ctx, judge_ref = build_learner_and_judge_context(
            stage=stage,
            target_ids=target_ids,
            standards_by_id=standards_by_id,
            extra_prereq_ids=prereq_ids,
            extra_next_ids=next_ids,
        )
        domain = domain_from_standard_id(target_ids[0] if target_ids else "", cat_to_name)
        seen_texts.add(norm_key)
        stats[f"kept_{stage}"] += 1
        out.append(
            {
                "id": str(row.get("id") or ""),
                "source": "mathfish",
                "problem": text,
                "answer": judge_ref,
                "transfer_problem": "",
                "transfer_answer": "",
                "domain": domain,
                "learner_stage": stage,
                "learner_stage_label": STAGES[stage]["label"],
                "learner_age_range": STAGES[stage]["age_range"],
                "learner_context": learner_ctx,
            }
        )
    return out, stats


def build_curriculum_subjects(
    standards: list[dict[str, Any]],
    standards_by_id: dict[str, dict[str, Any]],
    cat_to_name: dict[str, str],
) -> list[dict[str, Any]]:
    """Convert Achieve-the-Core grades 3-12 Standards into conceptual subjects (zero CCSS codes)."""
    subjects: list[dict[str, Any]] = []
    seen: set[str] = set()
    for node in standards:
        if node.get("level") != "Standard":
            continue
        sid = str(node.get("id") or "").strip()
        stage = stage_from_standard_id(sid)
        if stage is None:
            continue
        desc = clean_standard_text(node.get("description", ""))
        if len(desc) < 25:
            continue
        # Skip standards explicitly tied to physical classroom manipulatives or US currency.
        if _CLASSROOM_CUE_RE.search(desc) or _IMPERIAL_CUE_RE.search(desc):
            continue
        key = desc.lower()
        if key in seen:
            continue
        seen.add(key)

        domain = domain_from_standard_id(sid, cat_to_name)
        learner_ctx, judge_ref = build_learner_and_judge_context(
            stage=stage,
            target_ids=[sid],
            standards_by_id=standards_by_id,
        )
        slug = re.sub(r"[^a-z0-9]+", "_", f"{stage}_{domain}_{sid}".lower()).strip("_")
        # Keep the learner-facing subject concise, sentence-clean, and free of US standard IDs.
        if len(desc) <= 220:
            short_desc = desc
        else:
            first_sent = re.split(r"(?<=[.!?])\s+", desc, maxsplit=1)[0]
            if 40 <= len(first_sent) <= 220:
                short_desc = first_sent
            else:
                short_desc = desc[:219].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
        stage_compact = STAGES[stage]["label"].replace(" school (", ", ").rstrip(")")
        subjects.append(
            {
                "type": f"curriculum_{slug}",
                "description": f"{domain} ({stage_compact}) — {short_desc}",
                "domain": "math_curriculum",
                "math_domain": domain,
                "granularity": "concept",
                "source": "achieve_the_core",
                "reference": judge_ref,
                "learner_stage": stage,
                "learner_stage_label": STAGES[stage]["label"],
                "learner_age_range": STAGES[stage]["age_range"],
                "learner_context": learner_ctx,
            }
        )
    return subjects


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path, help="Output directory for mathfish + curriculum JSON(L) files")
    parser.add_argument("--standards-jsonl", type=Path, default=None, help="Local allenai/achieve-the-core standards.jsonl")
    parser.add_argument("--domain-groups-json", type=Path, default=None, help="Local domain_groups.json")
    parser.add_argument("--mathfish-train", type=Path, default=None, help="Local allenai/mathfish train.jsonl")
    parser.add_argument("--mathfish-dev", type=Path, default=None, help="Local allenai/mathfish dev.jsonl")
    parser.add_argument("--keep-imperial", action="store_true", help="Keep US imperial-unit word problems")
    parser.add_argument(
        "--allow-untagged",
        action="store_true",
        help="Also keep Mathfish problems without Achieve-the-Core standard links (by default only prerequisite-mapped problems are kept)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    standards = _load_jsonl_path_or_url(args.standards_jsonl, f"{ACHIEVE_BASE_URL}/standards.jsonl")
    domain_groups = _load_json_path_or_url(args.domain_groups_json, f"{ACHIEVE_BASE_URL}/domain_groups.json")
    standards_by_id = {str(s["id"]): s for s in standards if s.get("id")}
    cat_to_name = _domain_cat_map(domain_groups)

    mf_train_raw = _load_jsonl_path_or_url(args.mathfish_train, f"{MATHFISH_BASE_URL}/train.jsonl")
    mf_dev_raw = _load_jsonl_path_or_url(args.mathfish_dev, f"{MATHFISH_BASE_URL}/dev.jsonl")

    drop_imperial = not args.keep_imperial
    require_standards = not args.allow_untagged
    train_problems, train_stats = filter_and_build_mathfish_problems(
        mf_train_raw, standards_by_id, cat_to_name, drop_imperial=drop_imperial, require_standards=require_standards
    )
    val_problems, val_stats = filter_and_build_mathfish_problems(
        mf_dev_raw, standards_by_id, cat_to_name, drop_imperial=drop_imperial, require_standards=require_standards
    )
    curriculum_subjects = build_curriculum_subjects(standards, standards_by_id, cat_to_name)

    rng = random.Random(args.seed)
    rng.shuffle(train_problems)
    rng.shuffle(val_problems)
    rng.shuffle(curriculum_subjects)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.out_dir / "mathfish_problems_train.jsonl", train_problems)
    _write_jsonl(args.out_dir / "mathfish_problems_val.jsonl", val_problems)
    (args.out_dir / "subjects_math_curriculum_en.json").write_text(
        json.dumps(curriculum_subjects, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Mathfish train: {len(train_problems)} kept / {len(mf_train_raw)} raw | {dict(train_stats)}")
    print(f"Mathfish val:   {len(val_problems)} kept / {len(mf_dev_raw)} raw | {dict(val_stats)}")
    print(f"Curriculum subjects (grades 3-12 -> ISCED 1-3): {len(curriculum_subjects)}")
    print(f"Wrote outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
