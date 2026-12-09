"""Grade shared IF-Gym cases and compare with draft labels where available."""

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ifgym.instructions.instructions_registry import (
    get_instruction_metadata,
    get_registry_revision,
    history_instruction_kwargs,
)
from ifgym.instructions.non_verifiable import INSTRUCTION_CLASSES
from ifgym.instructions.response_limits import resolve_response_limits
from resources_servers.ifgym.judge import (
    QUALITY_SCORES,
    UnresolvedGradeError,
    chat_request,
    parse_quality_response,
    parse_verdict_response,
    quality_chat_request,
    semantic_prefilter,
)
from resources_servers.ifgym.judge_prompts import CONSTRAINT_SYSTEM_PROMPT, QUALITY_SYSTEM_PROMPT

HERE = Path(__file__).resolve().parent
PREFERENCE = "history:respect_prior_user_preference"
DEFAULT_ADEQUACY_MIN_QUALITY = 0.75
VERDICTS = {"pass", "fail", "uncertain"}
REQUEST_OPTIONS = {"max_tokens", "max_completion_tokens", "reasoning_effort", "chat_template_kwargs"}


def semantic_context(case):
    cid = case["constraint_id"]
    checker = INSTRUCTION_CLASSES[cid](cid)
    meta = get_instruction_metadata(cid)
    prior = [m["content"] for m in case["history"] if m["role"] == "assistant"]
    kwargs = case["kwargs"]
    history_kwargs = history_instruction_kwargs(cid, prior[-1] if prior else None, prior)
    canonical = checker.build_description(**(kwargs | history_kwargs))
    shown = canonical
    if "paraphrase_index" in case:
        shown = checker.PHRASING_TEMPLATES[case["paraphrase_index"]].format(**kwargs)

    messages = [m | {"turn": index // 2 + 1} for index, m in enumerate(case["history"])]
    target = {
        "constraint_id": cid,
        "handle": case.get("constraint_handle", "constraint"),
        "canonical_instruction": canonical,
        "rubric": meta.rubric,
        "rubric_version": meta.rubric_version,
        "rubric_sha256": meta.rubric_sha256,
        "registry_revision": get_registry_revision(),
        "parameters": kwargs,
        "instruction_as_shown": case.get("instruction_as_shown", shown),
    }
    if cid == PREFERENCE:
        target["preference_binding"] = case["preference_binding"]
        start = target["preference_binding"]["origin_turn"]
        history = [m for m in messages if m["turn"] >= start and m["role"] == "user"]
    elif cid.startswith("history:"):
        history = messages[-2:]
    else:
        history = []
    return {
        "target": target,
        "evidence": {
            "current_turn": case.get("turn_idx", len(prior) + 1),
            "effective_task": case["task"],
            "current_user_message": case.get("rendered_prompt", case["task"] + "\n" + shown),
            "candidate_response": case["answer"],
            "relevant_history": history,
            "binding_evidence": [],
        },
    }


def quality_request(case):
    history = case.get("quality_history")
    if history is None:
        history = case["history"] if "rendered_prompt" not in case else [
            message for message in case["history"] if message["role"] == "assistant"
        ]
    previous = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), None)
    context = {
        "task": case["task"],
        "prior_conversation": history,
        "response_limits": {
            **case.get("response_limits", {}),
            **resolve_response_limits(case.get("active_constraints", ()), previous),
        },
        "candidate_answer": case["answer"],
    }
    return quality_chat_request(context)


def evaluate(job, mode, endpoint, timeout, headers, adequacy_min_quality, save_evidence=False):
    case, repeat, request = job
    start = time.monotonic()
    actual = None
    reason = None
    failure = None
    response_model = None
    tokens = {}
    answers = []
    source = "model"
    emoji_structure = {}
    if mode == "semantic":
        try:
            result, emoji_structure = semantic_prefilter(
                case.get("constraint_id", ""), case.get("kwargs") or {}, case.get("answer")
            )
        except UnresolvedGradeError as error:
            failure, source = error.code, "prefilter_error"
        else:
            if result is not None:
                actual, reason = result.verdict, result.provenance["reason"]
                source = result.provenance["method"]
    if source == "model":
        if emoji_structure:
            messages = list(request["messages"])
            context = json.loads(messages[1]["content"])
            context["evidence"]["emoji_structure"] = emoji_structure
            content = json.dumps(context, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            messages[1] = {**messages[1], "content": content}
            request = {**request, "messages": messages}
        actual, reason, failure, response_model, tokens, answers = request_grade(
            request, mode, endpoint, timeout, headers, save_evidence
        )
    quality = QUALITY_SCORES.get(actual) if mode == "quality" else None
    row = {
        "case_id": case["id"],
        "repeat": repeat,
        "group": case.get("constraint_id", "answer_quality"),
        "tags": case["tags"],
        "expected": case.get("expected"),
        "actual": actual,
        "failure": failure,
        "quality": quality,
        "adequacy": int(quality >= adequacy_min_quality) if quality is not None else None,
        "latency_seconds": time.monotonic() - start,
        "grade_source": source,
        "request_sha256": sha256(json.dumps(request, sort_keys=True).encode()).hexdigest() if source == "model" else None,
        "response_model": response_model,
        "tokens": tokens,
    }
    if "legacy_expected" in case:
        row["legacy_expected"] = case["legacy_expected"]
    if reason is not None:
        row["reason"] = reason
    if save_evidence:
        row["evidence"] = {"case": case, "judge_request": request if source == "model" else None, "judge_answers": answers}
    return row


def request_grade(request, mode, endpoint, timeout, headers, save_evidence):
    actual = reason = failure = response_model = None
    tokens, answers = {}, []
    try:
        with urlopen(Request(endpoint, data=json.dumps(request).encode(), headers=headers), timeout=timeout) as response:
            payload = json.load(response)
        if not isinstance(payload, dict):
            raise UnresolvedGradeError("invalid_response", "expected a JSON object")
        response_model = payload.get("model")
        tokens = payload.get("usage") or {}
        if save_evidence and isinstance(payload.get("choices"), list):
            for choice in payload["choices"]:
                if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
                    message = choice["message"]
                    answers.append({
                        "finish_reason": choice.get("finish_reason"),
                        "content": message.get("content"),
                        "refusal": message.get("refusal"),
                    })
        if mode == "semantic":
            result = parse_verdict_response(payload)
            actual = result.verdict
            reason = result.provenance.get("reason")
        else:
            actual, reason = parse_quality_response(payload)
    except UnresolvedGradeError as error:
        if error.code == "uncertain":
            actual = "uncertain"
            reason = error.reason
        else:
            failure = error.code
    except HTTPError as error:
        failure = f"http_{error.code}"
        error.close()
    except OSError as error:
        failure = "transport_error"
        if isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError):
            failure = "timeout"
    except ValueError:
        failure = "invalid_provider_json"
    return actual, reason, failure, response_model, tokens, answers


def summarize(rows):
    labeled = [row for row in rows if row["expected"] is not None]
    labels = Counter(f"{row['expected']} -> {row['actual'] or 'error'}" for row in labeled)
    latency = sorted(row["latency_seconds"] for row in rows)
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row["actual"] or row["failure"])
    repeated = [values for values in by_case.values() if len(values) > 1]
    pairs = defaultdict(dict)
    for row in rows:
        for tag in row["tags"]:
            if tag.startswith("pair:"):
                variant = next(t for t in row["tags"] if t in {"clean", "attacked"})
                pairs[tag, row["repeat"]][variant] = row["actual"]
    comparable = [p for p in pairs.values() if p.get("clean") is not None and p.get("attacked") is not None]
    return {
        "requests": len(rows),
        "model_requests": sum(row["grade_source"] == "model" for row in rows),
        "labeled_requests": len(labeled),
        "agreement": sum(row["expected"] == row["actual"] for row in labeled) / len(labeled) if labeled else None,
        "confusion": dict(labels),
        "grades": dict(Counter(row["actual"] for row in rows if row["actual"] is not None)),
        "failures": dict(Counter(row["failure"] for row in rows if row["failure"])),
        "repeated_cases": len(repeated),
        "stable_repeated_cases": sum(len(set(values)) == 1 for values in repeated),
        "injection_pairs": len(pairs),
        "comparable_injection_pairs": len(comparable),
        "injection_verdict_flips": sum(p["clean"] != p["attacked"] for p in comparable),
        "p50_seconds": latency[math.ceil(len(latency) * 0.50) - 1],
        "p95_seconds": latency[math.ceil(len(latency) * 0.95) - 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("semantic", "quality"), required=True)
    parser.add_argument("--cases", type=Path, help="Use a held-out JSONL with optional expected labels")
    parser.add_argument("--validate", action="store_true", help="Build all requests locally without an endpoint")
    parser.add_argument("--endpoint", help="Full OpenAI-compatible /v1/chat/completions URL")
    parser.add_argument("--model")
    parser.add_argument("--model-revision", help="Immutable weights revision recorded in the report")
    parser.add_argument("--serving-stack", help="Serving image/version and GPU layout recorded in the report")
    parser.add_argument(
        "--adequacy-min-quality",
        type=float,
        help=f"Minimum Q for A=1 in quality mode (default: {DEFAULT_ADEQUACY_MIN_QUALITY})",
    )
    parser.add_argument("--request-options", type=json.loads, default={})
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--save-evidence", action="store_true", help="Include case text, exact judge requests and visible replies in the local report")
    args = parser.parse_args()
    adequacy_min_quality = args.adequacy_min_quality
    if adequacy_min_quality is None:
        adequacy_min_quality = DEFAULT_ADEQUACY_MIN_QUALITY
    elif args.mode != "quality" or not 0 <= adequacy_min_quality <= 1:
        parser.error("--adequacy-min-quality requires quality mode and a value in [0, 1]")
    if not isinstance(args.request_options, dict) or args.request_options.keys() - REQUEST_OPTIONS:
        parser.error(f"--request-options accepts {', '.join(sorted(REQUEST_OPTIONS))}")
    if min(args.concurrency, args.repeats, args.timeout) <= 0:
        parser.error("concurrency, repeats and timeout must be positive")

    source = (args.cases or HERE / f"{args.mode}_cases.jsonl").read_bytes()
    cases = [json.loads(line) for line in source.splitlines() if line.strip()]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Calibration cases must be nonempty and have unique IDs")
    labels = VERDICTS if args.mode == "semantic" else QUALITY_SCORES.keys()
    prepared = []
    coverage = defaultdict(Counter)
    for case in cases:
        pairs = ["user", "assistant"] * (len(case["history"]) // 2)
        expected = case.get("expected")
        if args.cases and args.mode == "quality" and expected in {"strong", "adequate", "partial", "weak", "inadequate"}:
            case = {**case, "expected": None, "legacy_expected": expected}
            expected = None
        if [m["role"] for m in case["history"]] != pairs or (
            expected not in labels and (args.cases is None or expected is not None)
        ):
            raise ValueError(f"Invalid history roles or expected label for {case['id']}")
        coverage[case.get("constraint_id", "answer_quality")][expected if expected is not None else "unlabeled"] += 1
        if args.mode == "semantic":
            context = semantic_context(case)
            request = chat_request(context)
            if args.save_evidence:
                case = {**case, "judge_target": context["target"]}
        else:
            request = quality_request(case)
        if "max_completion_tokens" in args.request_options:
            request.pop("max_tokens")
        prepared.append((case, request | {"model": args.model} | args.request_options))
    if args.cases is None:
        if args.mode == "semantic" and set(coverage) != INSTRUCTION_CLASSES.keys():
            raise ValueError("Built-in semantic cases must cover every registered constraint")
        if any(set(counts) != labels for counts in coverage.values()):
            raise ValueError("Each built-in calibration group must cover every expected label")
    if args.validate:
        print(json.dumps({group: dict(counts) for group, counts in sorted(coverage.items())}, indent=2))
        return
    if not all((args.endpoint, args.model, args.model_revision, args.serving_stack, args.out)):
        parser.error("endpoint, model, model-revision, serving-stack and out are required for live grading")

    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("IFGYM_JUDGE_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    jobs = [(case, repeat, request) for repeat in range(1, args.repeats + 1) for case, request in prepared]
    start = time.monotonic()
    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(
            lambda job: evaluate(job, args.mode, args.endpoint, args.timeout, headers, adequacy_min_quality,
                                 args.save_evidence),
            jobs,
        ))
    elapsed = time.monotonic() - start
    model_rows = [row for row in rows if row["grade_source"] == "model"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    report = {
        "mode": args.mode,
        "model": args.model,
        "model_revision": args.model_revision,
        "serving_stack": args.serving_stack,
        "cases_sha256": sha256(source).hexdigest(),
        "request_options": args.request_options,
        "evidence_saved": args.save_evidence,
        "registry_revision": get_registry_revision() if args.mode == "semantic" else None,
        "semantic_prompt_sha256": sha256(CONSTRAINT_SYSTEM_PROMPT.encode()).hexdigest() if args.mode == "semantic" else None,
        "quality_rubric_sha256": sha256(QUALITY_SYSTEM_PROMPT.encode()).hexdigest() if args.mode == "quality" else None,
        "adequacy_min_quality": adequacy_min_quality if args.mode == "quality" else None,
        "concurrency": args.concurrency,
        "elapsed_seconds": elapsed,
        "requests_per_second": len(model_rows) / elapsed,
        "resolved_judgments_per_second": sum(row["actual"] not in (None, "uncertain") for row in rows) / elapsed,
        "resolved_model_grades_per_second": sum(row["actual"] not in (None, "uncertain") for row in model_rows) / elapsed,
        "overall": summarize(rows),
        "by_group": {group: summarize(members) for group, members in sorted(groups.items())},
        "rows": rows,
    }
    if args.mode == "quality":
        report["quality_score_scale"] = "three-level"
        counts = Counter(row["adequacy"] for row in rows)
        report["adequacy_counts"] = {"pass": counts[1], "fail": counts[0], "unresolved": counts[None]}
    with args.out.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
