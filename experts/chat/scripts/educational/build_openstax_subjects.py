#!/usr/bin/env python3
"""Build an extended ``subjects_*.json`` file from OpenStax textbook scrapes.

Produces two clean topic granularities with zero leakage between learner and judge:
- ``section`` (canonical chapter-sections from ``title`` in book2dial or ``section_name``
  in hierarchical OpenStax): learner sees ``"{Domain} — {Title}"`` (plus an optional
  1-line natural focus); judge ``reference`` carries clean summary sentences + key terms
  (and learning objectives where present). Raw ``paragraphs.context`` is skipped.
- ``concept`` (glossary items from ``chapter_concept`` / ``key_terms``): learner sees
  ``"{Domain} — {Concept} (from {Title})"`` with NO definition leaked; judge ``reference``
  carries ``"{Concept}: {definition}"``.

By default keeps ALL sections and concepts (``--max-per-domain 0``) so nothing is dropped
(domain balancing happens at sampling time in ``prepare_educational.py``).

Supports both OpenStax JSON schemas (auto-detected per file):
1. **book2dial ``example_textbook_data``** (default GitHub fetch from ``eth-lre/book2dial``
   ``{business,math,science,social}_train_full.json``).
2. **Hierarchical OpenStax book schema**:
   ``data[book_i][chapter_id_j][section_id_k]`` with ``book_name``, ``section_name``,
   ``subject``, ``learning_objectives``, ``summary``, ``bold_terms``, ``key_terms``.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_SUBJECTS = SCRIPT_DIR / "subjects_en_US.json"
DEFAULT_OUT = SCRIPT_DIR / "subjects_openstax_en_US.json"

BOOK2DIAL_REF = "ff432fe230d8fd2bf6f285cee81c6d90eb8e64d8"
BOOK2DIAL_BASE_URL = (
    f"https://raw.githubusercontent.com/eth-lre/book2dial/{BOOK2DIAL_REF}/example_textbook_data"
)
DEFAULT_BOOK2DIAL_FILES: dict[str, str] = {
    "business": "business_train_full.json",
    "statistics": "math_train_full.json",
    "physics": "science_train_full.json",
    "psychology": "social_train_full.json",
}

_SMALL_TITLE_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "but",
    "by",
    "for",
    "from",
    "in",
    "into",
    "nor",
    "of",
    "on",
    "or",
    "over",
    "per",
    "the",
    "to",
    "vs",
    "with",
}

_META_SENTENCE_RE = re.compile(
    r"\b(?:this module|this chapter|this section|this textbook|the text|in this chapter|"
    r"in this section|will be used throughout|following sections?|as we will see|"
    r"we will explore|you will learn|at the end of this section)\b",
    re.I,
)
_SYLLABUS_VERB_RE = re.compile(
    r"^(?:describe|explain|identify|define|discuss|distinguish between|differentiate between|"
    r"compare and contrast|understand|summarize|list|outline|apply|analyze|evaluate|"
    r"calculate|solve|determine|demonstrate|recognize|interpret|state)\s+",
    re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_LATEX_CLEAN_RE = re.compile(r"\$\$?[^$]+\$\$?|\\\([^)]*\\\)|\\\[[^\]]*\\\]")
_WS_RE = re.compile(r"\s+")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slug(text: str, max_len: int = 48) -> str:
    return _SLUG_RE.sub("_", text.lower()).strip("_")[:max_len] or "topic"


def _clean_text(text: str) -> str:
    text = _LATEX_CLEAN_RE.sub("", text or "")
    text = text.replace("\u00a0", " ")
    return _WS_RE.sub(" ", text).strip()


def _smart_title_case(text: str) -> str:
    words = text.split()
    out: list[str] = []
    for i, w in enumerate(words):
        if i > 0 and w.lower() in _SMALL_TITLE_WORDS:
            out.append(w.lower())
        else:
            titled = w.title()
            titled = re.sub(r"(?<=[A-Za-z])'([A-Z])", lambda m: "'" + m.group(1).lower(), titled)
            out.append(titled)
    return " ".join(out)


def _format_heading(heading: str) -> str:
    clean = _clean_text(heading)
    letters = [c for c in clean if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.85:
        clean = _smart_title_case(clean)
    return clean


def _parse_maybe_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, dict):
        return list(val.keys())
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        if s.startswith("[") or s.startswith("{"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    return list(parsed.keys())
            except (SyntaxError, ValueError):
                pass
        return [s]
    return []


def _humanize_slug_title(raw_title: str) -> str:
    # "2-4-box-plots" -> "Box Plots", "1-1-being-a-professional-of-integrity" -> "Being a Professional of Integrity"
    s = re.sub(r"^\d+(?:-\d+)*-", "", raw_title.strip())
    s = s.replace("-", " ").replace("_", " ").strip()
    return _smart_title_case(_WS_RE.sub(" ", s)) if s else ""


def _truncate_sentences(text: str, max_chars: int = 520, *, drop_meta: bool = True) -> str:
    """Keep complete, substantive sentences up to ``max_chars`` (never cut mid-word)."""
    clean = _clean_text(text)
    if not clean:
        return ""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    kept: list[str] = []
    total = 0
    for sent in sentences:
        if drop_meta and _META_SENTENCE_RE.search(sent):
            continue
        if len(sent) < 20:
            continue
        add_len = len(sent) + (1 if kept else 0)
        if kept and total + add_len > max_chars:
            break
        if not kept and len(sent) > max_chars:
            cut = sent[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:- ")
            kept.append(cut + ".")
            break
        kept.append(sent)
        total += add_len
    return " ".join(kept)


def _natural_focus_phrase(objectives: list[str], title: str) -> str:
    """Rewrite the most relevant learning objective as a short plain learner focus."""
    title_words = {w for w in re.findall(r"[a-z]{4,}", title.lower())}
    candidates: list[tuple[int, str]] = []
    for obj in objectives:
        raw = _clean_text(str(obj)).rstrip(".")
        if len(raw) < 12 or len(raw) > 160:
            continue
        phrase = _SYLLABUS_VERB_RE.sub("", raw).strip()
        if not phrase:
            continue
        phrase = phrase[0].lower() + phrase[1:]
        overlap = sum(1 for w in re.findall(r"[a-z]{4,}", phrase.lower()) if w in title_words)
        candidates.append((overlap, phrase))
    if not candidates:
        return ""
    candidates.sort(key=lambda x: (-x[0], len(x[1])))
    best = candidates[0][1]
    if len(best) > 110:
        best = best[:110].rsplit(" ", 1)[0].rstrip(",;:- ")
    return best


def _build_section_description(domain_label: str, title: str, objectives: list[str]) -> str:
    header = f"{domain_label} — {title}"
    focus = _natural_focus_phrase(objectives, title)
    if focus and focus.lower() not in title.lower():
        return f"{header} (understanding {focus})"
    return header


def _build_concept_description(domain_label: str, concept_name: str, section_title: str = "") -> str:
    if section_title and section_title.lower() != concept_name.lower():
        return f"{domain_label} — {concept_name} (from {section_title})"
    return f"{domain_label} — {concept_name}"


def _build_section_reference(
    *,
    summary: str,
    objectives: list[str],
    bold_terms: list[str],
    concepts: list[tuple[str, str]],
) -> str:
    """Build concise, factual judge-only reference (complete sentences, no raw paragraphs)."""
    parts: list[str] = []
    clean_sum = _truncate_sentences(summary, max_chars=460, drop_meta=True)
    if clean_sum:
        parts.append(clean_sum)

    clean_objs = [_clean_text(str(o)).rstrip(".") for o in objectives if len(_clean_text(str(o))) >= 12]
    if clean_objs:
        parts.append("Learning objectives: " + "; ".join(clean_objs[:3]) + ".")

    # Deduplicate concise bold terms preserving order (skip full bolded sentences or quote fragments).
    seen_terms: set[str] = set()
    clean_terms: list[str] = []
    for t in bold_terms:
        ct = _clean_text(str(t)).strip(" \t\"'`.,;:")
        if 2 <= len(ct) <= 45 and '"' not in ct and len(ct.split()) <= 5 and ct.lower() not in seen_terms:
            seen_terms.add(ct.lower())
            clean_terms.append(ct)
    if clean_terms:
        parts.append("Key terms: " + ", ".join(clean_terms[:10]) + ".")

    # If summary was empty or meta-only (common in intro Statistics modules), include up to 3 concept definitions.
    if not clean_sum and concepts:
        defs = [f"{n}: {d.rstrip('.')}." for n, d in concepts[:3]]
        parts.append("Key concepts: " + _truncate_sentences(" ".join(defs), max_chars=420, drop_meta=False))

    return " ".join(parts).strip()


def extract_book2dial_entries(
    raw: dict[str, Any] | list[dict[str, Any]],
    *,
    domain: str,
    include_concepts: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract (section_entries, concept_entries) from a book2dial ``*_train_full.json`` dump.

    Groups rows by canonical ``title`` (ignoring noisy ``section_title`` callout boxes) and
    emits every unique section plus every unique ``chapter_concept``.
    """
    rows = raw["data"] if isinstance(raw, dict) and "data" in raw else raw
    if not isinstance(rows, list):
        return [], []

    domain_label = domain.replace("_", " ").title()

    # Aggregate metadata per canonical section ``title`` across rows.
    by_title: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_title = str(row.get("title") or "").strip()
        if not raw_title:
            continue
        bucket = by_title.setdefault(
            raw_title,
            {
                "title": _humanize_slug_title(raw_title),
                "summary": "",
                "objectives": [],
                "bold_terms": [],
                "concepts": {},
            },
        )
        summary = str(row.get("chapter_summary") or "").strip()
        if len(summary) > len(bucket["summary"]):
            bucket["summary"] = summary
        for obj in _parse_maybe_list(row.get("chapter_learning_objectives")):
            s = _clean_text(str(obj))
            if s and s not in bucket["objectives"]:
                bucket["objectives"].append(s)
        for term in _parse_maybe_list(row.get("bold_terms")):
            s = _clean_text(str(term))
            if s and s not in bucket["bold_terms"]:
                bucket["bold_terms"].append(s)
        for item in _parse_maybe_list(row.get("chapter_concept")):
            if not isinstance(item, dict):
                continue
            name = _clean_text(str(item.get("name") or ""))
            cdesc = _clean_text(str(item.get("description") or ""))
            if len(name) >= 2 and len(cdesc) >= 12:
                bucket["concepts"].setdefault(name.lower(), (name, cdesc))

    sections: list[dict[str, Any]] = []
    concepts: list[dict[str, Any]] = []
    seen_concepts: set[str] = set()

    for raw_title, info in by_title.items():
        clean_title = info["title"]
        if not clean_title:
            continue
        concept_pairs = list(info["concepts"].values())
        ref = _build_section_reference(
            summary=info["summary"],
            objectives=info["objectives"],
            bold_terms=info["bold_terms"],
            concepts=concept_pairs,
        )
        entry: dict[str, Any] = {
            "type": f"openstax_{_slug(domain, 16)}_{_slug(clean_title, 36)}",
            "description": _build_section_description(domain_label, clean_title, info["objectives"]),
            "source": "openstax_book2dial",
            "domain": domain,
            "granularity": "section",
        }
        if ref:
            entry["reference"] = ref
        sections.append(entry)

        if include_concepts:
            for ckey, (name, cdesc) in info["concepts"].items():
                if ckey in seen_concepts:
                    continue
                seen_concepts.add(ckey)
                cref = _truncate_sentences(f"{name}: {cdesc.rstrip('.')}.", max_chars=480, drop_meta=False)
                concepts.append(
                    {
                        "type": f"openstax_{_slug(domain, 16)}_concept_{_slug(name, 32)}",
                        "description": _build_concept_description(domain_label, name, section_title=clean_title),
                        "source": "openstax_book2dial",
                        "domain": domain,
                        "granularity": "concept",
                        "reference": cref,
                    }
                )
    return sections, concepts


def _is_hierarchical_openstax(raw: Any) -> bool:
    """Detect ``data[book_i][chapter_id_j][section_id_k]`` OpenStax scrape structure."""
    if not isinstance(raw, dict) or "data" in raw:
        return False
    for book_val in raw.values():
        if not isinstance(book_val, dict):
            continue
        for chap_val in book_val.values():
            if not isinstance(chap_val, dict):
                continue
            for sec_val in chap_val.values():
                if isinstance(sec_val, dict) and (
                    "book_name" in sec_val or "section_name" in sec_val or "learning_objectives" in sec_val
                ):
                    return True
    return False


def extract_hierarchical_entries(
    raw: dict[str, Any],
) -> dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Extract per-domain ``(section_entries, concept_entries)`` from hierarchical OpenStax JSON."""
    by_domain: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    seen_sections: set[str] = set()
    seen_concepts: set[str] = set()

    for book_id, chapters in raw.items():
        if not isinstance(chapters, dict):
            continue
        for _chap_id, sections_map in chapters.items():
            if not isinstance(sections_map, dict):
                continue
            for _sec_id, sec in sections_map.items():
                if not isinstance(sec, dict):
                    continue
                book_name = _clean_text(str(sec.get("book_name") or book_id))
                subject = _clean_text(str(sec.get("subject") or book_name))
                sec_name = _format_heading(str(sec.get("section_name") or ""))
                summary = str(sec.get("summary") or "")
                objectives = [str(x) for x in _parse_maybe_list(sec.get("learning_objectives"))]
                bold = [str(x) for x in _parse_maybe_list(sec.get("bold_terms"))]

                concept_map: dict[str, tuple[str, str]] = {}
                key_terms_raw = sec.get("key_terms")
                if isinstance(key_terms_raw, dict):
                    for k, v in key_terms_raw.items():
                        cn = _clean_text(str(k))
                        cd = _clean_text(str(v)) if isinstance(v, str) else ""
                        if len(cn) >= 2 and len(cd) >= 12:
                            concept_map[cn.lower()] = (cn, cd)
                else:
                    for item in _parse_maybe_list(key_terms_raw):
                        if isinstance(item, dict):
                            cn = _clean_text(str(item.get("name") or item.get("term") or ""))
                            cd = _clean_text(str(item.get("description") or item.get("definition") or ""))
                            if len(cn) >= 2 and len(cd) >= 12:
                                concept_map[cn.lower()] = (cn, cd)

                domain_key = _slug(subject or book_name, 24)
                sec_list, con_list = by_domain.setdefault(domain_key, ([], []))

                if sec_name:
                    skey = f"{domain_key}::{sec_name.lower()}"
                    if skey not in seen_sections:
                        seen_sections.add(skey)
                        ref = _build_section_reference(
                            summary=summary,
                            objectives=objectives,
                            bold_terms=bold,
                            concepts=list(concept_map.values()),
                        )
                        entry: dict[str, Any] = {
                            "type": f"openstax_{domain_key}_{_slug(sec_name, 36)}",
                            "description": _build_section_description(book_name or subject, sec_name, objectives),
                            "source": "openstax_hierarchical",
                            "domain": domain_key,
                            "granularity": "section",
                        }
                        if ref:
                            entry["reference"] = ref
                        sec_list.append(entry)

                for ckey, (cn, cd) in concept_map.items():
                    if ckey in seen_concepts:
                        continue
                    seen_concepts.add(ckey)
                    cref = _truncate_sentences(f"{cn}: {cd.rstrip('.')}.", max_chars=480, drop_meta=False)
                    con_list.append(
                        {
                            "type": f"openstax_{domain_key}_concept_{_slug(cn, 32)}",
                            "description": _build_concept_description(book_name or subject, cn, section_title=sec_name),
                            "source": "openstax_hierarchical",
                            "domain": domain_key,
                            "granularity": "concept",
                            "reference": cref,
                        }
                    )
    return by_domain


def _fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "apertus2-rl-infra/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_subjects(
    *,
    inputs: list[Path],
    fetch_book2dial: bool,
    base_subjects_path: Path | None,
    max_per_domain: int = 0,
    include_concepts: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    domain_buckets: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}

    sources: list[tuple[str, Any]] = []
    if inputs:
        for path in inputs:
            raw = json.loads(path.read_text(encoding="utf-8"))
            stem = path.stem.replace("_train_full", "")
            domain_name = "statistics" if stem == "math" else ("physics" if stem == "science" else ("psychology" if stem == "social" else stem))
            sources.append((domain_name, raw))
    elif fetch_book2dial:
        for domain, fname in DEFAULT_BOOK2DIAL_FILES.items():
            url = f"{BOOK2DIAL_BASE_URL}/{fname}"
            print(f"Fetching {url} ...")
            sources.append((domain, _fetch_json(url)))

    for label, raw in sources:
        if _is_hierarchical_openstax(raw):
            extracted = extract_hierarchical_entries(raw)
            for dom, (secs, cons) in extracted.items():
                s0, c0 = domain_buckets.setdefault(dom, ([], []))
                s0.extend(secs)
                c0.extend(cons if include_concepts else [])
        else:
            secs, cons = extract_book2dial_entries(raw, domain=label, include_concepts=include_concepts)
            s0, c0 = domain_buckets.setdefault(label, ([], []))
            s0.extend(secs)
            c0.extend(cons)

    rng = random.Random(seed)
    openstax_entries: list[dict[str, Any]] = []
    for dom in sorted(domain_buckets):
        secs, cons = domain_buckets[dom]
        if max_per_domain > 0 and len(secs) + len(cons) > max_per_domain:
            secs = list(secs)
            cons = list(cons)
            rng.shuffle(secs)
            rng.shuffle(cons)
            n_sec = min(len(secs), max_per_domain // 2)
            n_con = min(len(cons), max_per_domain - n_sec)
            combined = secs[:n_sec] + cons[:n_con]
        else:
            combined = secs + cons
        openstax_entries.extend(combined)

    base_entries: list[dict[str, Any]] = []
    if base_subjects_path is not None and base_subjects_path.exists():
        for item in json.loads(base_subjects_path.read_text(encoding="utf-8")):
            entry = dict(item)
            entry.setdefault("source", "usersim")
            entry.setdefault("domain", "general")
            base_entries.append(entry)

    result = base_entries + openstax_entries

    seen_types: dict[str, int] = {}
    for entry in result:
        t = entry["type"]
        if t in seen_types:
            seen_types[t] += 1
            entry["type"] = f"{t}_{seen_types[t]}"
        else:
            seen_types[t] = 1
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--input",
        type=Path,
        nargs="*",
        default=[],
        help="Local OpenStax JSON file(s) (book2dial or hierarchical schema). If omitted, fetches book2dial from GitHub.",
    )
    parser.add_argument(
        "--base-subjects",
        type=Path,
        default=DEFAULT_BASE_SUBJECTS,
        help="Base subjects JSON (e.g. subjects_en_US.json) to merge with OpenStax topics. Pass '' to omit.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output subjects JSON path")
    parser.add_argument(
        "--max-per-domain",
        type=int,
        default=0,
        help="Optional cap per domain/book (default 0 = keep ALL sections and concepts)",
    )
    parser.add_argument(
        "--no-concepts",
        action="store_true",
        help="Emit only canonical section topics, omitting chapter_concept entries",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base = args.base_subjects if str(args.base_subjects) else None
    subjects = build_subjects(
        inputs=list(args.input),
        fetch_book2dial=not bool(args.input),
        base_subjects_path=base,
        max_per_domain=args.max_per_domain,
        include_concepts=not args.no_concepts,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(subjects, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    by_dom: dict[str, dict[str, int]] = {}
    for s in subjects:
        dom = s.get("domain", "general")
        gran = s.get("granularity", "base")
        counts = by_dom.setdefault(dom, {})
        counts[gran] = counts.get(gran, 0) + 1
    print(f"Wrote {len(subjects)} subjects to {args.out}")
    for dom, counts in sorted(by_dom.items()):
        print(f"  {dom}: {counts} (total={sum(counts.values())})")


if __name__ == "__main__":
    main()
