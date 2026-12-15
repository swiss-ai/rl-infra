"""Replay saved IF-Gym turns against a dedicated judge and compare request limits."""

import argparse
from datetime import datetime, timezone
import asyncio
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import statistics
import time
from urllib.parse import urlsplit

import httpx

from calibrate import semantic_context
from resources_servers.ifgym.judge import (
    UnresolvedGradeError,
    chat_request,
    parse_quality_response,
    parse_verdict_response,
    quality_chat_request,
    quality_context,
)


def jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def requests(dataset, rollouts, model, count):
    episodes = {row["episode"]["sample_id"]: row["episode"]["turns"] for row in jsonl(dataset)}
    pool = []
    for row in jsonl(rollouts):
        details = row["info"]["turn_details"]
        previous = []
        for turn in details:
            index = turn["turn_idx"] - 1
            source_turns = episodes[row["info"]["sample_id"]]
            source_turn = source_turns[index]
            answer = turn["response"]
            if turn.get("quality_gate_open"):
                context = quality_context(source_turn, source_turns[:index], previous, answer)
                pool.append(("quality", quality_chat_request(context)))
            for check in turn["checks"]:
                if check.get("provenance", {}).get("request_sha256"):
                    case = {
                        "constraint_id": check["constraint_id"],
                        "kwargs": check.get("kwargs") or {},
                        "history": [
                            item
                            for past, reply in zip(source_turns, previous)
                            for item in (
                                {"role": "user", "content": past["rendered_prompt"]},
                                {"role": "assistant", "content": reply},
                            )
                        ],
                        "turn_idx": turn["turn_idx"],
                        "task": source_turn.get("task_text") or next(
                            (past["task_text"] for past in reversed(source_turns[:index]) if past.get("task_text")), ""
                        ),
                        "rendered_prompt": turn["prompt"],
                        "instruction_as_shown": check["instruction_as_shown"],
                        "answer": answer,
                    }
                    pool.append(("semantic", chat_request(semantic_context(case))))
            previous.append(answer)
    if not pool:
        raise ValueError("Saved rollouts did not contain any judge requests")
    random.Random(42).shuffle(pool)
    return [
        (kind, body | {"model": model, "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False}})
        for kind, body in (pool[i % len(pool)] for i in range(count))
    ]


def lower_p95(values):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[int(0.95 * (len(ordered) - 1))], 3)


async def run_profile(endpoint, headers, workload, concurrency, legacy):
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(
        trust_env=False, headers=headers, limits=httpx.Limits(max_connections=concurrency),
        timeout=httpx.Timeout(180, connect=10), follow_redirects=False,
    ) as client:
        for _, body in workload[:4]:
            reply = await client.post(f"{endpoint}/chat/completions", json=body)
            reply.raise_for_status()
        started_at = datetime.now(timezone.utc).isoformat()
        start = time.monotonic()

        async def grade(kind, body):
            queued_at = time.monotonic()
            dispatched_at = None

            async def dispatch():
                nonlocal dispatched_at
                async with semaphore:
                    dispatched_at = time.monotonic()
                    async with asyncio.timeout(180):
                        reply = await client.post(f"{endpoint}/chat/completions", json=body)
                        reply.raise_for_status()
                        payload = reply.json()
                        if kind == "quality":
                            verdict, _ = parse_quality_response(payload)
                            return verdict
                        return parse_verdict_response(payload).verdict

            verdict = None
            timeout_type = None
            try:
                if legacy:
                    async with asyncio.timeout(180):
                        verdict = await dispatch()
                else:
                    verdict = await dispatch()
                status = "uncertain" if verdict == "uncertain" else "resolved"
            except (TimeoutError, httpx.TimeoutException) as error:
                timeout_type = type(error).__name__
                status = "queue_timeout" if dispatched_at is None else "request_timeout"
            except httpx.HTTPStatusError as error:
                status = f"http_{error.response.status_code}"
            except UnresolvedGradeError as error:
                status = error.code
            except (httpx.RequestError, ValueError) as error:
                status = type(error).__name__
            finished = time.monotonic()
            return {
                "kind": kind,
                "status": status,
                "verdict": verdict,
                **({"timeout_type": timeout_type} if timeout_type else {}),
                "queue_seconds": (dispatched_at or finished) - queued_at,
                "request_seconds": finished - dispatched_at if dispatched_at is not None else None,
            }

        rows = await asyncio.gather(*(grade(kind, body) for kind, body in workload))
        duration = time.monotonic() - start
    resolved = [row for row in rows if row["status"] == "resolved"]
    request_times = [row["request_seconds"] for row in resolved]
    return {
        "concurrency": concurrency,
        "legacy_deadline": legacy,
        "started_at": started_at,
        "seconds": round(duration, 2),
        "resolved_per_second": round(len(resolved) / duration, 3),
        "statuses": Counter(row["status"] for row in rows),
        "resolved_request_p50_seconds": round(statistics.median(request_times), 3) if resolved else None,
        "resolved_request_p95_seconds": lower_p95(request_times),
        "queue_p95_seconds": lower_p95([row["queue_seconds"] for row in rows]),
    }, rows


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "rollouts", "judge", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--job", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--model", default="Qwen3.8-27B")
    parser.add_argument("--count", default=2048, type=int)
    parser.add_argument("--profiles", nargs="+", default=["16:legacy", "16", "32", "48", "64"])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    workload = requests(args.dataset, args.rollouts, args.model, args.count)
    digest = sha256(json.dumps(workload, ensure_ascii=False).encode()).hexdigest()
    print(json.dumps({"request_mix": Counter(kind for kind, _ in workload), "request_sha256": digest}), flush=True)
    if args.prepare_only:
        return
    if (args.judge / "job-id").read_text().strip() != args.job:
        raise ValueError("Judge job ID did not match the requested dedicated test job")
    endpoint = (args.judge / "endpoint").read_text().strip()
    address = urlsplit(endpoint)
    if (address.scheme, address.netloc, address.path, address.query, address.fragment) != (
        "http", f"{args.node}:8011", "/v1", "", "",
    ):
        raise ValueError("Judge endpoint did not match the verified allocation")
    headers = {"Authorization": f"Bearer {(args.judge / 'api-key').read_text().strip()}"}
    args.out.mkdir(parents=True, exist_ok=True)
    for profile in args.profiles:
        limit, _, deadline = profile.partition(":")
        summary, rows = await run_profile(endpoint, headers, workload, int(limit), deadline == "legacy")
        summary.update(job=args.job, request_sha256=digest, model=args.model)
        (args.out / f"profile-{profile.replace(':', '-')}.json").write_text(
            json.dumps({"summary": summary, "requests": rows}, indent=2) + "\n"
        )
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
