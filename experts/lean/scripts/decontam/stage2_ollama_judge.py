#!/usr/bin/env python3
"""Stage 2 Semantic Mathematical Equivalence Judge via Ollama Cloud / Pro.

Reads Stage 1 high-recall candidate pairs and classifies each (train_row, miniF2F_row)
pair using an Ollama Cloud reasoning model (default: `deepseek-v4-pro:cloud`) with
strict `content`-only JSON parsing, automatic retries, and resumable JSONL output.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

SYSTEM_PROMPT = """You are a strict mathematical benchmark decontamination auditor for Lean 4 theorem proving (benchmark: miniF2F).

You will be given two math problems:
- Problem A (Training candidate): may include an informal statement and always includes a Lean 4 formal statement.
- Problem B (miniF2F benchmark): includes an informal statement and a Lean 4 formal statement.

Decide whether Problem A leaks Problem B into training. Classify into ONE of three labels:
1. "EXACT_DUPLICATE": Mathematically the same problem, including:
   - verbatim or paraphrased wording (e.g., renamed people/variables like Angela -> Manjul, LaTeX/formatting differences),
   - different Lean 4 formalizations of the same problem (e.g., Q vs R, N vs Z, >= vs <=, Real.rpow vs ^, implicit vs explicit binders, extra unused variables),
   - "find the value" (existential) vs "prove the value equals c" of the same problem,
   - same problem with a minor redundant hypothesis added or omitted.
2. "NEAR_VARIANT": Not identical, BUT so closely related that a proof of A directly leaks or trivially solves B (e.g., A proves a strictly stronger version of B, A adds an extra conjunct to B's exact conclusion, or A is a direct restatement of the exact same competition problem with a minor tweak).
3. "DISTINCT": A genuinely different mathematical problem (even if in the same topic, sharing standard notation like Fibonacci recurrence or 3x3 matrix indices, or using a different equation/constants with a different proof/answer).

Respond with ONLY a valid JSON object (no markdown fences, no extra prose):
{"label": "EXACT_DUPLICATE" | "NEAR_VARIANT" | "DISTINCT", "reason": "<concise 1-sentence justification>"}
"""

JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def build_user_prompt(cand: dict[str, Any]) -> str:
    t_inf = (cand.get("train_informal") or "").strip() or "(none provided)"
    v_inf = (cand.get("val_informal") or "").strip() or "(none provided)"
    return (
        f"=== Problem A (Training candidate: {cand['train_theorem_name']}) ===\n"
        f"Informal:\n{t_inf[:1500]}\n\n"
        f"Formal Lean 4:\n{cand['train_formal'][:1500]}\n\n"
        f"=== Problem B (miniF2F [{cand['val_split']}]: {cand['val_theorem_name']}) ===\n"
        f"Informal:\n{v_inf[:1500]}\n\n"
        f"Formal Lean 4:\n{cand['val_formal'][:1500]}\n\n"
        "Return JSON with keys `label` and `reason`."
    )


def parse_judgment(text: str) -> tuple[str, str]:
    raw = text.strip()
    m = JSON_OBJ_RE.search(raw)
    if m:
        try:
            obj = json.loads(m.group(0))
            label = str(obj.get("label", "")).strip().upper()
            reason = str(obj.get("reason", "")).strip()
            if label in ("EXACT_DUPLICATE", "NEAR_VARIANT", "DISTINCT"):
                return label, reason
        except Exception:
            pass
    upper = raw.upper()
    for lbl in ("EXACT_DUPLICATE", "NEAR_VARIANT", "DISTINCT"):
        if lbl in upper:
            return lbl, raw[:240]
    return "PARSE_ERROR", raw[:240]


async def judge_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    endpoint: str,
    model: str,
    cand: dict[str, Any],
    num_predict: int = 8192,
    max_retries: int = 4,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": num_predict},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(cand)},
        ],
    }
    last_err = ""
    async with sem:
        for attempt in range(max_retries):
            t0 = time.monotonic()
            try:
                resp = await client.post(endpoint, json=payload, timeout=240.0)
                if resp.status_code == 200:
                    data = resp.json()
                    msg = data.get("message", {})
                    content = str(msg.get("content", "") or "")
                    label, reason = parse_judgment(content)
                    if label != "PARSE_ERROR" or attempt == max_retries - 1:
                        return {
                            "pair_id": cand["pair_id"],
                            "train_idx": cand["train_idx"],
                            "train_uuid": cand["train_uuid"],
                            "train_theorem_name": cand["train_theorem_name"],
                            "val_split": cand["val_split"],
                            "val_theorem_name": cand["val_theorem_name"],
                            "channels": cand["channels"],
                            "scores": cand["scores"],
                            "label": label,
                            "reason": reason,
                            "elapsed_s": round(time.monotonic() - t0, 2),
                            "prompt_eval_count": data.get("prompt_eval_count"),
                            "eval_count": data.get("eval_count"),
                        }
                    last_err = f"parse_error: {content[:120]}"
                else:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(min(2.0 * (2**attempt), 20.0))

    return {
        "pair_id": cand["pair_id"],
        "train_idx": cand["train_idx"],
        "train_uuid": cand["train_uuid"],
        "train_theorem_name": cand["train_theorem_name"],
        "val_split": cand["val_split"],
        "val_theorem_name": cand["val_theorem_name"],
        "channels": cand["channels"],
        "scores": cand["scores"],
        "label": "ERROR",
        "reason": last_err[:240],
        "elapsed_s": 0.0,
    }


async def run_batch(args: argparse.Namespace) -> None:
    inp_path = Path(args.input)
    out_path = Path(args.output)
    cands = [json.loads(l) for l in inp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        cands = cands[: args.limit]

    done_ids: set[str] = set()
    existing_counts: Counter[str] = Counter()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("label") in ("EXACT_DUPLICATE", "NEAR_VARIANT", "DISTINCT"):
                done_ids.add(r["pair_id"])
                existing_counts[r["label"]] += 1

    todo = [c for c in cands if c["pair_id"] not in done_ids]
    print(
        f"[stage2] Model={args.model} | total={len(cands)} | already_done={len(done_ids)} "
        f"({dict(existing_counts)}) | remaining={len(todo)} | concurrency={args.concurrency}",
        flush=True,
    )
    if not todo:
        return

    sem = asyncio.Semaphore(args.concurrency)
    t_start = time.monotonic()
    counts = Counter(existing_counts)
    completed = 0

    async with httpx.AsyncClient() as client:
        tasks = [
            asyncio.create_task(
                judge_one(client, sem, args.endpoint, args.model, cand, num_predict=args.num_predict)
            )
            for cand in todo
        ]
        with out_path.open("a", encoding="utf-8") as fout:
            for coro in asyncio.as_completed(tasks):
                res = await coro
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                fout.flush()
                counts[res["label"]] += 1
                completed += 1
                if completed % 25 == 0 or completed == len(todo):
                    dt = time.monotonic() - t_start
                    rate = completed / max(dt, 1e-6)
                    eta = (len(todo) - completed) / max(rate, 1e-6)
                    print(
                        f"[stage2] {completed}/{len(todo)} ({rate:.2f} pair/s, ETA {eta/60:.1f}m) | {dict(counts)}",
                        flush=True,
                    )

    print(f"[stage2] DONE in {(time.monotonic()-t_start)/60:.2f}m | final={dict(counts)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="deepseek-v4-pro:cloud")
    p.add_argument("--endpoint", default="http://localhost:11434/api/chat")
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument("--num-predict", type=int, default=8192)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    asyncio.run(run_batch(args))


if __name__ == "__main__":
    main()
