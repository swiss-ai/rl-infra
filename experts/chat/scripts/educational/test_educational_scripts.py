#!/usr/bin/env python3
"""Unit tests for prepare_educational.py, make_openers.py, and behavioral.py."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from aiohttp import web

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import behavioral
import build_openstax_subjects
import make_openers
import prepare_educational


def test_behavioral_and_prepare_spec_rows() -> None:
    persona = {
        "uuid": "abc123",
        "persona": "Mary Alberti is a routine-obsessed food service specialist.",
        "education_level": "high_school",
        "occupation": "fast_food_or_counter_worker",
        "age": 28,
        "sex": "Female",
        "city": "Madison",
        "state": "WI",
        "country": "USA",
    }
    enriched = behavioral.ensure_ocean_traits(persona, seed=42)
    assert all(t in enriched for t in ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"))
    profile = behavioral.compute_behavioral_profile(enriched)
    assert 0.0 <= profile["patience"] <= 1.0
    assert behavioral.persona_display_name(enriched) == "Mary Alberti"

    prompt_prob = (SCRIPT_DIR / "prompts" / "learner_system_problem.txt").read_text(encoding="utf-8")
    prompt_subj = (SCRIPT_DIR / "prompts" / "learner_system_subject.txt").read_text(encoding="utf-8")
    row_prob = prepare_educational.build_spec_row(
        kind="problem",
        persona_raw=persona,
        topic={
            "problem": "Solve 3x = 12.",
            "answer": "4",
            "transfer_problem": "Solve 5x = 20.",
            "transfer_answer": "4",
            "pre_solve_rate": 0.25,
            "pre_solve_rate_transfer_problem": 0.3,
        },
        prompt_problem=prompt_prob,
        prompt_subject=prompt_subj,
        incremental_ratio=0.6,
        seed=7,
        row_id="train-problem-000000",
    )
    assert row_prob["kind"] == "problem"
    assert row_prob["locale"] == "en_US"
    assert row_prob["language"] == "English"
    assert "Solve 3x = 12." in row_prob["learner_system"]
    assert row_prob["answer"] == "4"
    assert row_prob["persona_name"] == "Mary Alberti"

    row_subj = prepare_educational.build_spec_row(
        kind="subject",
        persona_raw=persona,
        topic={"type": "algebra_functions", "description": "Algebra, functions, and graph interpretation"},
        prompt_problem=prompt_prob,
        prompt_subject=prompt_subj,
        incremental_ratio=0.6,
        seed=8,
        row_id="train-subject-000000",
    )
    assert row_subj["kind"] == "subject"
    assert row_subj["locale"] == "en_US"
    assert "Algebra, functions, and graph interpretation" in row_subj["learner_system"]
    assert row_subj["answer"] == ""
    assert all(v is not None for v in row_subj.values())
    assert all(v is not None for v in row_prob.values())

    row_openstax = prepare_educational.build_spec_row(
        kind="subject",
        persona_raw=persona,
        topic={
            "type": "openstax_statistics_concept_random_sampling",
            "description": "Statistics — Random Sampling (from Definitions of Statistics)",
            "domain": "statistics",
            "granularity": "concept",
            "reference": "Random Sampling: every member of the population has an equal chance of being selected.",
        },
        prompt_problem=prompt_prob,
        prompt_subject=prompt_subj,
        incremental_ratio=0.6,
        seed=9,
        row_id="train-subject-000001",
    )
    assert row_openstax["answer"] == "Random Sampling: every member of the population has an equal chance of being selected."
    assert row_openstax["subject_domain"] == "statistics"

    # Domain-balanced sampling should give equal weight to small and large domains,
    # and split section vs concept evenly within a domain that has both.
    imbalanced_subjects = [
        {"type": "g1", "description": "General 1", "domain": "general"},
        {"type": "s1", "description": "Stat sec 1", "domain": "statistics", "granularity": "section"},
        *[
            {"type": f"sc{i}", "description": f"Stat con {i}", "domain": "statistics", "granularity": "concept"}
            for i in range(10)
        ],
    ]
    import random

    sampled = prepare_educational._sample_subjects(imbalanced_subjects, 20, random.Random(42))
    assert sum(1 for x in sampled if x["domain"] == "general") == 10
    stat_sampled = [x for x in sampled if x["domain"] == "statistics"]
    assert len(stat_sampled) == 10
    assert sum(1 for x in stat_sampled if x["granularity"] == "section") == 5
    assert sum(1 for x in stat_sampled if x["granularity"] == "concept") == 5


def test_make_openers_end_to_end(tmp_path: Path) -> None:
    specs_path = tmp_path / "specs.jsonl"
    out_path = tmp_path / "train.jsonl"
    specs_path.write_text(
        json.dumps(
            {
                "row_id": "train-problem-000000",
                "kind": "problem",
                "locale": "en_US",
                "language": "English",
                "problem": "Solve 3x = 12.",
                "answer": "4",
                "learner_system": "You are Alex, a learner.",
                "persona_name": "Alex",
                "persona_text": "Alex",
                "interaction_style": "neutral",
                "disclosure_style": "incremental",
                "patience": 0.5,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    attempts = {"learner": 0}

    async def run() -> None:
        app = web.Application()

        async def handler(request: web.Request) -> web.Response:
            body: dict[str, Any] = await request.json()
            if "expert judge" in body["messages"][0]["content"]:
                return web.json_response(
                    {"choices": [{"message": {"content": json.dumps({"explanation": "good", "rating": "success"})}}]}
                )
            attempts["learner"] += 1
            if attempts["learner"] == 1:
                text = "As an AI language model in this simulation, here is my question."
            else:
                text = "Hey, I'm stuck on 3x = 12 — how do I figure out x?"
            return web.json_response({"choices": [{"message": {"content": text}}]})

        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        try:
            args = type(
                "Args",
                (),
                {
                    "specs_path": specs_path,
                    "out_path": out_path,
                    "base_url": f"http://127.0.0.1:{port}/v1",
                    "model": "mock-gemma",
                    "api_key": "",
                    "prompts_dir": SCRIPT_DIR / "prompts",
                    "concurrency": 4,
                    "gate_retries": 2,
                    "no_gate": False,
                    "no_structured_gate": False,
                    "max_tokens": 128,
                    "temperature": 1.0,
                    "allow_thinking": False,
                    "timeout_s": 30.0,
                    "http_retries": 0,
                    "limit": None,
                },
            )()
            await make_openers._run(args)
        finally:
            await runner.cleanup()

    asyncio.run(run())
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert attempts["learner"] == 2
    assert rows[0]["messages"] == [{"role": "user", "content": "Hey, I'm stuck on 3x = 12 — how do I figure out x?"}]
    assert rows[0]["tutoring"]["opener"] == rows[0]["messages"][0]["content"]


def test_maybe_decontaminate_uses_sft_data_api(tmp_path: Path) -> None:
    sft_repo = tmp_path / "sft-data-apertus2"
    pkg_dir = sft_repo / "src" / "sft_data"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "decon.py").write_text(
        """
import os

LOADED = []

class FakeIndex:
    def match(self, u):
        return (0, 1.0) if "contaminated" in u else None

def load(names):
    LOADED.append((os.environ.get("SFT_DATA_ROOT"), list(names)))
    return FakeIndex()

def units(texts):
    return [t.lower().split() for t in texts]
""",
        encoding="utf-8",
    )

    data_root = tmp_path / "sft_root"
    bdir = data_root / "benchmarks_apertus2"
    (bdir / "general_v2").mkdir(parents=True)
    (bdir / "general_v10").mkdir(parents=True)
    (bdir / "stem_v1").mkdir(parents=True)

    problems = [
        {"problem": "Clean algebra question", "transfer_problem": "Another clean question"},
        {"problem": "This is CONTAMINATED math", "transfer_problem": "Clean"},
        {"problem": "Clean main", "transfer_problem": "Transfer is contaminated here"},
    ]
    for mod in [m for m in list(sys.modules) if m == "sft_data" or m.startswith("sft_data.")]:
        del sys.modules[mod]

    kept, dropped = prepare_educational._maybe_decontaminate(
        problems,
        sft_data_dir=sft_repo,
        benchmarks_root=bdir,
        benchmark_names=["general", "stem"],
        skip_decon=False,
    )
    assert dropped == 2
    assert len(kept) == 1
    assert kept[0]["problem"] == "Clean algebra question"
    import sft_data.decon as fake_decon  # type: ignore[import-not-found]

    assert fake_decon.LOADED == [
        (str(data_root.resolve()), ["benchmarks_apertus2/general_v10", "benchmarks_apertus2/stem_v1"])
    ]


def test_build_openstax_subjects_both_schemas(tmp_path: Path) -> None:
    # 1) book2dial example_textbook_data schema
    b2d_path = tmp_path / "business_train_full.json"
    b2d_path.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "title": "1-1-being-a-professional-of-integrity",
                        "section_title": "Acting with Integrity",
                        "chapter_learning_objectives": "['Explain integrity in business', 'Distinguish ethics and law']",
                        "chapter_summary": "Ethics sets the standards that govern personal and professional behavior.",
                        "bold_terms": "['stakeholders', 'integrity']",
                        "chapter_concept": [
                            {"name": "stakeholders", "description": "individuals and entities affected by a business's decisions"},
                        ],
                        "paragraphs": [{"context": "Full textbook paragraph.", "id": "p1"}],
                    },
                    {
                        "title": "2-4-box-plots",
                        "section_title": "Collaborative Exercise",
                        "chapter_learning_objectives": "[]",
                        "chapter_summary": "Box plots give a good graphical image of the concentration of the data.",
                        "bold_terms": "['box plot', 'quartiles']",
                        "chapter_concept": [
                            {"name": "Random Sampling", "description": "a method of selecting a sample with equal probability for each member"},
                        ],
                        "paragraphs": [{"context": "Raw exercise paragraph.", "id": "p2"}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # 2) Hierarchical OpenStax schema: data[book_i][chapter_id_j][section_id_k]
    hier_path = tmp_path / "openstax_hier.json"
    hier_path.write_text(
        json.dumps(
            {
                "book_1": {
                    "chap_1": {
                        "sec_1": {
                            "book_name": "University Physics",
                            "section_name": "NEWTON'S SECOND LAW",
                            "subject": "Physics",
                            "learning_objectives": ["Apply F = ma to net force problems"],
                            "summary": "Acceleration is proportional to net force and inversely proportional to mass.",
                            "bold_terms": {"net force": [10], "inertia": [42]},
                            "key_terms": {"Newton's second law": "The acceleration of a system is directly proportional to the net external force."},
                            "index_terms": ["acceleration"],
                            "content": ["Paragraph text."],
                            "splits": [{"sub_1": {"text": "Sub text", "text_indices": [0], "images": []}}],
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    subjects = build_openstax_subjects.build_subjects(
        inputs=[b2d_path, hier_path],
        fetch_book2dial=False,
        base_subjects_path=SCRIPT_DIR / "subjects_en_US.json",
        max_per_domain=0,
        seed=42,
    )
    types = [s["type"] for s in subjects]
    assert len(types) == len(set(types))
    descs = [s["description"] for s in subjects]
    # Canonical titles are kept even when section_title is a callout box ("Collaborative Exercise").
    assert any("Being a Professional of Integrity" in d for d in descs)
    assert any("Box Plots" in d for d in descs)
    assert not any("Collaborative Exercise" in d for d in descs)
    assert any("Newton's Second Law" in d for d in descs)
    assert any(s.get("source") == "usersim" and s.get("domain") == "general" for s in subjects)
    # Learner description must NOT leak glossary definitions, while judge reference carries them.
    stakeholder_concept = [s for s in subjects if s["type"].endswith("stakeholders")][0]
    assert "individuals and entities affected" not in stakeholder_concept["description"]
    assert "individuals and entities affected" in stakeholder_concept["reference"]
    assert any("Random Sampling" in s["description"] for s in subjects)
    assert "key terms:" not in " ".join(descs).lower()
