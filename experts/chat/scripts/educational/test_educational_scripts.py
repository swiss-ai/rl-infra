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
import build_mathfish_data
import build_textbook_subjects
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

    row_textbook = prepare_educational.build_spec_row(
        kind="subject",
        persona_raw=persona,
        topic={
            "type": "textbook_statistics_concept_random_sampling",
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
    assert row_textbook["answer"] == "Random Sampling: every member of the population has an equal chance of being selected."
    assert row_textbook["subject_domain"] == "statistics"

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


def test_build_textbook_subjects_both_schemas(tmp_path: Path) -> None:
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

    # 2) Hierarchical textbook schema: data[book_i][chapter_id_j][section_id_k]
    hier_path = tmp_path / "textbook_hier.json"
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

    subjects = build_textbook_subjects.build_subjects(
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


def test_build_mathfish_data_and_student_persona_integration() -> None:
    domain_groups = {
        "Ratios & Proportional Relationships": {"domain_cats": ["RP"], "description": "ratios"},
        "Number & Operations - Fractions": {"domain_cats": ["NF"], "description": "fractions"},
        "Functions": {"domain_cats": ["F"], "description": "functions"},
    }
    standards = [
        {
            "id": "K.CC.A.1",
            "level": "Standard",
            "description": "Count to 100 by ones and by tens.",
            "connections": {"progress from": [], "progress to": [], "related": []},
        },
        {
            "id": "4.NF.A.1",
            "level": "Standard",
            "description": "Explain why a fraction a/b is equivalent to (n*a)/(n*b) using visual models.",
            "connections": {"progress from": [], "progress to": ["6.RP.A.1"], "related": []},
        },
        {
            "id": "6.RP.A.1",
            "level": "Standard",
            "description": "Understand the concept of a ratio and use ratio language (see 6.RP.A.3) to describe a relationship between two quantities.",
            "connections": {
                "progress from": ["4.NF.A.1"],
                "progress to": ["F-IF.A.1"],
                "related": ["6.RP.A.2"],
            },
        },
        {
            "id": "6.RP.A.2",
            "level": "Standard",
            "description": "Understand the concept of a unit rate associated with a ratio.",
            "connections": {"progress from": [], "progress to": [], "related": []},
        },
        {
            "id": "F-IF.A.1",
            "level": "Standard",
            "description": "Understand that a function assigns to each element of the domain exactly one element of the range.",
            "connections": {"progress from": ["6.RP.A.1"], "progress to": [], "related": []},
        },
    ]
    standards_by_id = {s["id"]: s for s in standards}
    cat_to_name = build_mathfish_data._domain_cat_map(domain_groups)

    raw_problems = [
        # Valid lower-secondary metric problem
        {
            "id": "mf_ok_1",
            "metadata": {"problem_activity_type": "practice", "grade / subject": "grade-6"},
            "text": "Task\nA baker mixes 300 grams of flour with 200 grams of water. What is the ratio of flour to water, and how much flour is needed for 1000 grams of water?",
            "elements": {},
            "standards": [["Addressing", "6.RP.A.1"]],
        },
        # Valid upper-secondary problem (stage inferred from standard ID when grade/subject is None)
        {
            "id": "mf_ok_2",
            "metadata": {"problem_activity_type": "task", "grade / subject": None},
            "text": "Determine whether the rule that assigns each integer n to n^2 - 1 defines a function, and find its value when n = -4.",
            "elements": {},
            "standards": [["Alignment", "F-IF.A.1"]],
        },
        # Dropped: embedded Desmos iframe in HTML even though elements is empty
        {
            "id": "mf_drop_iframe",
            "metadata": {
                "problem_activity_type": "task",
                "grade / subject": "algebra-2",
                "problem_activity_html": '<p>Look at <iframe src="https://www.desmos.com/x"></iframe></p>',
            },
            "text": "Experiment with the calculator to see if the curve is a parabola and explain your window choice.",
            "elements": {},
            "standards": [["Addressing", "F-IF.A.1"]],
        },
        # Dropped: classroom partner prompt
        {
            "id": "mf_drop_partner",
            "metadata": {"problem_activity_type": "practice", "grade / subject": "grade-6"},
            "text": "Discuss with your partner how you found the ratio of red marbles to blue marbles in the bag.",
            "elements": {},
            "standards": [["Addressing", "6.RP.A.1"]],
        },
        # Dropped: imperial units
        {
            "id": "mf_drop_imperial",
            "metadata": {"problem_activity_type": "practice", "grade / subject": "grade-4"},
            "text": "A recipe calls for 3 cups of milk and 2 gallons of water. How many pints of liquid are used in total?",
            "elements": {},
            "standards": [["Addressing", "4.NF.A.1"]],
        },
        # Dropped: K-2 grade
        {
            "id": "mf_drop_k2",
            "metadata": {"problem_activity_type": "practice", "grade / subject": "grade-1"},
            "text": "Count forward from 15 to 25 and write each number you say in order on a blank sheet.",
            "elements": {},
            "standards": [["Addressing", "K.CC.A.1"]],
        },
    ]

    kept, stats = build_mathfish_data.filter_and_build_mathfish_problems(
        raw_problems, standards_by_id, cat_to_name, drop_imperial=True
    )
    assert [p["id"] for p in kept] == ["mf_ok_1", "mf_ok_2"]
    assert stats["skip_html_visual"] == 1
    assert stats["skip_classroom_cue"] == 1
    assert stats["skip_imperial"] == 1
    assert stats["skip_stage_k2_or_unknown"] == 1

    mf1 = kept[0]
    assert mf1["learner_stage"] == "lower_secondary"
    assert mf1["domain"] == "Ratios & Proportional Relationships"
    # Zero US CCSS codes anywhere in learner or judge text.
    assert "6.RP" not in mf1["learner_context"]
    assert "6.RP" not in mf1["answer"]
    assert "F-IF" not in mf1["answer"]
    assert "What you already know:" in mf1["learner_context"]
    assert "What you have NOT learned yet" in mf1["learner_context"]
    assert "Optional follow-up" in mf1["learner_context"]
    assert "Out-of-scope advanced methods" in mf1["answer"]

    # Curriculum subjects exclude K-2 and strip CCSS codes.
    curr_subjects = build_mathfish_data.build_curriculum_subjects(standards, standards_by_id, cat_to_name)
    assert all(s["learner_stage"] in {"primary", "lower_secondary", "upper_secondary"} for s in curr_subjects)
    assert len(curr_subjects) == 4  # 4.NF.A.1, 6.RP.A.1, 6.RP.A.2, F-IF.A.1
    assert all("6.RP" not in s["description"] and "6.RP" not in s["reference"] for s in curr_subjects)

    # Integration with prepare_educational: student persona overrides adult Nemotron persona.
    adult_persona = {
        "uuid": "adult-1",
        "persona": "Robert Vance is a 52-year-old corporate attorney from Ohio.",
        "education_level": "graduate",
        "occupation": "lawyer",
        "age": 52,
        "state": "OH",
    }
    prompt_prob = (SCRIPT_DIR / "prompts" / "learner_system_problem.txt").read_text(encoding="utf-8")
    prompt_subj = (SCRIPT_DIR / "prompts" / "learner_system_subject.txt").read_text(encoding="utf-8")

    spec_mf = prepare_educational.build_spec_row(
        kind="problem",
        persona_raw=adult_persona,
        topic=mf1,
        prompt_problem=prompt_prob,
        prompt_subject=prompt_subj,
        incremental_ratio=0.6,
        seed=42,
        row_id="train-mathfish-000000",
    )
    assert spec_mf["learner_stage"] == "lower_secondary"
    assert spec_mf["problem_source"] == "mathfish"
    assert "Robert Vance" not in spec_mf["persona_text"]
    assert "lawyer" not in spec_mf["persona_text"]
    assert "lower secondary school" in spec_mf["persona_text"]
    assert "<LEARNER_LEVEL>" in spec_mf["learner_system"]
    assert "Out-of-scope advanced methods" in spec_mf["answer"]
    assert all(v is not None for v in spec_mf.values())

    # Full split mixing preserves total row count and matches the 70/15/10/5 default ratios.
    split_rows = prepare_educational._build_split(
        split="train",
        problems=[{"problem": "Solve 2x = 8.", "answer": "4"} for _ in range(10)],
        subjects=[{"type": "g1", "description": "General topic", "domain": "general"}],
        personas=[adult_persona],
        num_rows=20,
        problem_ratio=0.20,
        prompt_problem=prompt_prob,
        prompt_subject=prompt_subj,
        incremental_ratio=0.6,
        seed=42,
        mathfish_problems=kept,
        mathfish_ratio=0.05,
        curriculum_subjects=curr_subjects,
        curriculum_subject_ratio=0.10,
    )
    assert len(split_rows) == 20
    assert sum(1 for r in split_rows if r["problem_source"] == "mathfish") == 1   # 5%
    assert sum(1 for r in split_rows if r["problem_source"] == "eduardo") == 3    # 15%
    assert sum(1 for r in split_rows if r["kind"] == "subject" and r["learner_stage"]) == 2   # 10%
    assert sum(1 for r in split_rows if r["kind"] == "subject" and not r["learner_stage"]) == 14  # 70%
    assert all(all(v is not None for v in r.values()) for r in split_rows)
