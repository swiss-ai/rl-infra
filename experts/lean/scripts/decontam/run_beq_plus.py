#!/usr/bin/env python3
"""Deterministic BEq+ (Poiroux et al., EMNLP 2025 style) Lean 4 v4.36.0 equivalence checker.

Tests both directions (`train -> miniF2F` and `miniF2F -> train`) over Stage-1 candidate pairs
via a running Kimina Lean Server, requiring `#print axioms __beq_tgt` to explicitly include
`__beq_src` and contain zero `sorryAx` and zero elaboration errors.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

DECL_RE = re.compile(r"(?m)^[ \t]*(?:private\s+|protected\s+)?(theorem|lemma)\s+([A-Za-z0-9_'.]+)")
ASSIGN_BY_RE = re.compile(r":=\s*by\b[\s\S]*$")

BEQ_TACTIC_BLOCK = """  try simp only [ge_iff_le, gt_iff_lt] at *
  first
  | exact __beq_src
  | exact __beq_src _
  | exact __beq_src _ _
  | exact __beq_src _ _ _
  | exact __beq_src _ _ _ _
  | (intros; first
     | exact __beq_src
     | exact_mod_cast __beq_src
     | (apply __beq_src; all_goals first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto | simp_all [ge_iff_le, gt_iff_lt])
     | (apply __beq_src _; all_goals first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto)
     | (apply __beq_src _ _; all_goals first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto)
     | (simpa [ge_iff_le, gt_iff_lt] using __beq_src)
     | (simpa [ge_iff_le, gt_iff_lt] using __beq_src ‹_›)
     | (have h_beq := __beq_src; first
        | exact h_beq
        | exact_mod_cast h_beq
        | simpa [ge_iff_le, gt_iff_lt] using h_beq
        | (rcases h_beq with ⟨h1, h2⟩; first | exact h1 | exact h2 | assumption | tauto)
        | tauto
        | (convert h_beq using 1 <;> first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto))
     | (convert __beq_src <;> first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto | simp [ge_iff_le, gt_iff_lt])
     | (convert __beq_src _ <;> first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto | simp [ge_iff_le, gt_iff_lt])
     | (convert __beq_src _ _ <;> first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto | simp [ge_iff_le, gt_iff_lt])
     | (convert __beq_src _ _ _ <;> first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto | simp [ge_iff_le, gt_iff_lt])
     | (convert __beq_src _ _ _ _ <;> first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto | simp [ge_iff_le, gt_iff_lt])
     | (convert __beq_src _ _ _ _ _ <;> first | assumption | rfl | norm_cast | ring | linarith | omega | norm_num | tauto | simp [ge_iff_le, gt_iff_lt])
     | (solve_by_elim [__beq_src]))"""


def split_helpers_and_sig(formal_stmt: str) -> tuple[str, str] | None:
    matches = list(DECL_RE.finditer(formal_stmt))
    if not matches:
        return None
    m = matches[-1]
    helpers = formal_stmt[: m.start()].strip()
    sig = ASSIGN_BY_RE.sub("", formal_stmt[m.end() :]).strip()
    return (helpers, sig) if sig else None


def build_direction_snippet(src_formal: str, tgt_formal: str, extra_opts: str = "") -> str | None:
    s1 = split_helpers_and_sig(src_formal)
    s2 = split_helpers_and_sig(tgt_formal)
    if s1 is None or s2 is None:
        return None
    h1, sig1 = s1
    h2, sig2 = s2
    helpers_block = (h1 + "\n\n" if h1 else "") + (h2 + "\n\n" if h2 and h2 != h1 else "")
    return (
        "import Mathlib\n"
        "import Aesop\n\n"
        "set_option maxHeartbeats 200000\n"
        + (f"{extra_opts}\n" if extra_opts else "")
        + "open BigOperators Real Nat Topology Rat\n\n"
        + "namespace BEqCheck\n\n"
        + helpers_block
        + f"axiom __beq_src {sig1}\n\n"
        + f"theorem __beq_tgt {sig2} := by\n"
        + BEQ_TACTIC_BLOCK
        + "\n\n"
        + "#print axioms __beq_tgt\n"
        + "end BEqCheck\n"
    )


def parse_beq_response(result_obj: dict[str, Any]) -> tuple[bool, bool, str]:
    if result_obj.get("error"):
        return False, True, str(result_obj["error"])[:160]
    resp = result_obj.get("response")
    if not isinstance(resp, dict) or "env" not in resp:
        return False, True, "missing_env"
    has_err = False
    used_src = False
    has_sorry = False
    axiom_line = ""
    first_err = ""
    for m in resp.get("messages") or []:
        sev = m.get("severity", "")
        data = str(m.get("data", ""))
        if sev == "error":
            has_err = True
            if not first_err:
                first_err = data[:160]
        elif sev == "warning" and "sorry" in data:
            has_sorry = True
        elif sev == "info" and "depends on axioms:" in data:
            axiom_line = data
            if "__beq_src" in data:
                used_src = True
            if "sorryAx" in data:
                has_sorry = True
    if has_err or has_sorry:
        return False, has_err, first_err or "sorry"
    if used_src:
        return True, False, axiom_line.strip()[:160]
    return False, False, f"vacuous_no_src_used: {axiom_line.strip()[:120]}"


async def check_one_snippet(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    headers: dict[str, str],
    custom_id: str,
    code: str,
    timeout_s: float = 15.0,
) -> tuple[bool, bool, str]:
    payload = {"snippets": [{"id": custom_id, "code": code}], "timeout": timeout_s}
    async with sem:
        for attempt in range(2):
            try:
                r = await client.post(f"{url}/api/check", json=payload, headers=headers, timeout=timeout_s + 20.0)
                if r.status_code == 200:
                    results = r.json().get("results") or []
                    if results:
                        return parse_beq_response(results[0])
                await asyncio.sleep(0.5 * (attempt + 1))
            except Exception as exc:
                if attempt == 1:
                    return False, True, f"{type(exc).__name__}: {exc}"[:160]
                await asyncio.sleep(0.5)
    return False, True, "empty_results"


async def main() -> None:
    url = os.environ["KIMINA_URL"].rstrip("/")
    api_key = os.environ.get("KIMINA_API_KEY", "")
    inp_path, out_path, summary_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    inflight = int(os.environ.get("BEQ_INFLIGHT", "128"))

    cands = [json.loads(l) for l in inp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sem = asyncio.Semaphore(inflight)
    t0 = time.monotonic()

    async with httpx.AsyncClient() as client:
        async def eval_pair(c: dict[str, Any]) -> dict[str, Any]:
            extra = ""
            if c["val_theorem_name"] == "imosl_2007_algebra_p6":
                extra = "set_option maxRecDepth 2000"
            elif c["val_theorem_name"] == "algebra_sum1onsqrt2to1onsqrt10000lt198":
                extra = "set_option maxRecDepth 100000"
            fwd_code = build_direction_snippet(c["train_formal"], c["val_formal"], extra)
            bwd_code = build_direction_snippet(c["val_formal"], c["train_formal"], extra)
            if fwd_code is None or bwd_code is None:
                return {**{k: c[k] for k in ("pair_id", "train_idx", "train_uuid", "train_theorem_name", "val_split", "val_theorem_name")}, "beq_status": "parse_skip", "fwd": False, "bwd": False}
            (fwd_ok, _, fwd_msg), (bwd_ok, _, bwd_msg) = await asyncio.gather(
                check_one_snippet(client, sem, url, headers, f"{c['pair_id']}__fwd", fwd_code),
                check_one_snippet(client, sem, url, headers, f"{c['pair_id']}__bwd", bwd_code),
            )
            status = "BEQ_BIDIRECTIONAL" if (fwd_ok and bwd_ok) else ("BEQ_FWD_ONLY" if fwd_ok else ("BEQ_BWD_ONLY" if bwd_ok else "BEQ_NONE"))
            return {
                "pair_id": c["pair_id"],
                "train_idx": c["train_idx"],
                "train_uuid": c["train_uuid"],
                "train_theorem_name": c["train_theorem_name"],
                "val_split": c["val_split"],
                "val_theorem_name": c["val_theorem_name"],
                "beq_status": status,
                "fwd": fwd_ok,
                "bwd": bwd_ok,
                "fwd_detail": fwd_msg if fwd_ok else "",
                "bwd_detail": bwd_msg if bwd_ok else "",
            }

        tasks = [asyncio.create_task(eval_pair(c)) for c in cands]
        counts: Counter[str] = Counter()
        results: list[dict[str, Any]] = []
        for coro in asyncio.as_completed(tasks):
            res = await coro
            results.append(res)
            counts[res["beq_status"]] += 1

    results.sort(key=lambda r: (r["beq_status"] == "BEQ_NONE", r["pair_id"]))
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_pairs": len(results),
        "counts": dict(counts),
        "unique_train_bidir": len({r["train_idx"] for r in results if r["beq_status"] == "BEQ_BIDIRECTIONAL"}),
        "unique_train_any_dir": len({r["train_idx"] for r in results if r["beq_status"] in ("BEQ_BIDIRECTIONAL", "BEQ_FWD_ONLY", "BEQ_BWD_ONLY")}),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
