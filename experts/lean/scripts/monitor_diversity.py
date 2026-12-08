#!/usr/bin/env python3
"""Asynchronous CPU sidecar / offline diversity & memorization monitor for Lean 4 RL v3.

Reads NeMo-RL's existing per-step ``train_data_step*.jsonl`` dumps (written by Patches
0043-0044 when ``env.train_dump_text_only: true``) with ZERO impact on GPU/training
step latency, and computes:

  - M9  (Within-group Lean proof diversity, arXiv:2210.02410):
        ``diversity/within_group_proof_vendi``,
        ``diversity/within_group_verified_proof_vendi``
  - M10 (Within-group ``<think>`` CoT diversity):
        ``diversity/within_group_think_vendi``,
        ``diversity/within_group_think_distinct4``
  - M11 (Across-batch Lean tactic diversity):
        ``diversity/batch_tactic_eff_count`` (exp(H_tactic)),
        ``diversity/batch_unique_proof_skeleton_ratio``
  - M12 (Epoch-2+ prompt revisit & proof-hash memorization):
        ``memorization/revisited_prompt_frac``,
        ``memorization/revisited_vs_fresh_pass_gap``,
        ``memorization/exact_proof_hash_repeat_rate``

Usage:
    # One-shot offline scan of a run's log directory:
    python3 experts/lean/scripts/monitor_diversity.py /path/to/out/logs/<RUN>

    # Live sidecar watcher logging into the same W&B run:
    python3 experts/lean/scripts/monitor_diversity.py /path/to/out/logs/<RUN> \
        --watch --poll-interval 30 \
        --wandb-entity apertus --wandb-project apertus2-lean-expert --wandb-run-id <RUN>
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Text & Lean 4 Proof Extraction Helpers
# ---------------------------------------------------------------------------

STEP_FILE_RE = re.compile(r"train_data_step(\d+)\.jsonl$")
THINK_BLOCK_RE = re.compile(r"<\|out\|>think<\|hdr\|>(.*?)(?:<\|/out\|>|<\|out\|>)", re.DOTALL)
REPLY_BLOCK_RE = re.compile(r"<\|out\|>reply<\|hdr\|>(.*?)(?:<\|/out\|>|$)", re.DOTALL)
FENCE_RE = re.compile(r"```(?:lean4?|)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
LINE_COMMENT_RE = re.compile(r"--[^\n]*")
BLOCK_COMMENT_RE = re.compile(r"/-.*?-/", re.DOTALL)
WORD_RE = re.compile(r"[A-Za-z0-9_]+")
WS_RE = re.compile(r"\s+")

CANONICAL_LEAN_TACTICS: tuple[str, ...] = (
    "simp_all",
    "simp",
    "aesop",
    "omega",
    "linarith",
    "nlinarith",
    "ring_nf",
    "ring",
    "norm_num",
    "tauto",
    "decide",
    "positivity",
    "polyrith",
    "field_simp",
    "rfl",
    "trivial",
    "exact",
    "assumption",
    "have",
    "induction",
    "rcases",
    "cases",
    "obtain",
    "calc",
    "by_contra",
    "by_cases",
    "use",
    "exists",
    "refine",
    "suffices",
    "intros",
    "intro",
    "constructor",
    "funext",
    "ext",
    "congr",
    "rewrite",
    "rw",
    "apply",
    "specialize",
    "match",
    "contradiction",
    "exfalso",
    "push_neg",
    "contrapose",
    "split_ifs",
    "gcongr",
    "trans",
    "norm_cast",
    "push_cast",
    "fin_cases",
    "interval_cases",
)

# Order longest-first so e.g. `simp_all` matches before `simp`, `nlinarith` before `linarith`.
_TACTIC_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(CANONICAL_LEAN_TACTICS, key=len, reverse=True)) + r")\b"
)


def extract_assistant_text(row: dict[str, Any]) -> str:
    """Extract the assistant generation text from a ``train_data_step*.jsonl`` row."""
    content = row.get("content")
    roles = row.get("role")
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content:
        # Handle nested [[{role, content}, ...]] (val_data_step*.jsonl format)
        if len(content) == 1 and isinstance(content[0], list):
            content = content[0]
        # List of chat dicts: pick last assistant turn
        if isinstance(content[0], dict):
            for msg in reversed(content):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    return str(msg.get("content") or "")
            for msg in reversed(content):
                if isinstance(msg, dict) and "content" in msg:
                    return str(msg.get("content") or "")
        # List of strings from batched_message_log_to_flat_message:
        # [system?, user_prompt, assistant_output, env_obs_status?]
        if isinstance(content[0], str):
            if isinstance(roles, list) and len(roles) == len(content):
                for r, c in zip(reversed(roles), reversed(content)):
                    if r == "assistant":
                        return str(c or "")
            for c in reversed(content):
                if isinstance(c, str) and "<|out|>" in c:
                    return c
            # Skip short trailing environment observation strings (e.g. "completed", "compile_error")
            if len(content) >= 3 and isinstance(content[-1], str) and len(content[-1]) < 80 and "\n" not in content[-1]:
                return str(content[-2] or "")
            return str(content[-1] or "")
    for key in ("response", "generation", "output", "text"):
        if isinstance(row.get(key), str):
            return row[key]
    return ""


def split_think_and_reply(text: str) -> tuple[str, str]:
    """Split Apertus-2 framed assistant output into ``(think, reply)``."""
    if not text:
        return "", ""
    m_think = THINK_BLOCK_RE.search(text)
    m_reply = REPLY_BLOCK_RE.search(text)
    think = m_think.group(1) if m_think else ""
    reply = m_reply.group(1) if m_reply else ("" if m_think else text)
    return think, reply


def extract_final_lean_body(reply: str) -> str:
    """Extract comment-stripped Lean proof body from the final fenced block in ``reply``."""
    if not reply:
        return ""
    blocks = FENCE_RE.findall(reply)
    code = blocks[-1] if blocks else reply
    code = BLOCK_COMMENT_RE.sub(" ", code)
    code = LINE_COMMENT_RE.sub("", code)
    # Strip up to `:=` if a theorem signature precedes the proof body.
    assign_idx = code.find(":=")
    if assign_idx != -1:
        code = code[assign_idx + 2 :]
    return code.strip()


def extract_tactic_sequence(proof_body: str) -> list[str]:
    """Extract ordered canonical Lean 4 tactics from a comment-stripped proof body."""
    if not proof_body:
        return []
    return _TACTIC_PATTERN.findall(proof_body)


def normalize_proof_skeleton(proof_body: str) -> str:
    """Canonicalized proof skeleton string for hashing and uniqueness checks."""
    tactics = extract_tactic_sequence(proof_body)
    if tactics:
        return " ".join(tactics)
    return WS_RE.sub(" ", proof_body).strip()


def normalized_proof_hash(proof_body: str) -> str:
    """SHA-1 digest of whitespace/comment-normalized proof body."""
    norm = WS_RE.sub(" ", proof_body).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Vendi Score (Friedman & Dieng, TMLR 2023, arXiv:2210.02410)
# ---------------------------------------------------------------------------


def vendi_score_from_vectors(vectors: list[np.ndarray]) -> float:
    """Compute exact cosine-kernel Vendi Score in ``[1, n]`` for ``n`` dense vectors."""
    n = len(vectors)
    if n <= 1:
        return 1.0
    mat = np.stack(vectors, axis=0).astype(np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    # Zero vectors get zero similarity with others and 1.0 self-similarity.
    valid = norms[:, 0] > 1e-12
    normed = np.zeros_like(mat)
    normed[valid] = mat[valid] / norms[valid]
    k_mat = normed @ normed.T
    # Ensure exact PSD unit diagonal (self-similarity = 1.0)
    np.clip(k_mat, 0.0, 1.0, out=k_mat)
    np.fill_diagonal(k_mat, 1.0)
    eigvals = np.linalg.eigvalsh(k_mat / float(n))
    eigvals = eigvals[eigvals > 1e-12]
    if eigvals.size == 0:
        return 1.0
    entropy = -float(np.sum(eigvals * np.log(eigvals)))
    return float(math.exp(entropy))


def tactic_bigram_vector(tactics: list[str], dim: int = 256) -> np.ndarray:
    """Hashed unigram + bigram TF vector over Lean 4 tactic sequence."""
    vec = np.zeros(dim, dtype=np.float32)
    if not tactics:
        return vec
    for t in tactics:
        idx = int(hashlib.blake2b(t.encode("utf-8"), digest_size=4).hexdigest(), 16) % dim
        vec[idx] += 1.0
    for a, b in zip(tactics, tactics[1:]):
        bg = f"{a}>{b}".encode("utf-8")
        idx = int(hashlib.blake2b(bg, digest_size=4).hexdigest(), 16) % dim
        vec[idx] += 1.0
    return vec


def hashed_4gram_vector(text: str, dim: int = 2048, max_tokens: int = 2000) -> np.ndarray:
    """Hashed word 4-gram TF vector over ``<think>`` text."""
    vec = np.zeros(dim, dtype=np.float32)
    if not text:
        return vec
    words = WORD_RE.findall(text.lower())[:max_tokens]
    if len(words) < 4:
        for w in words:
            idx = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16) % dim
            vec[idx] += 1.0
        return vec
    for i in range(len(words) - 3):
        gram = " ".join(words[i : i + 4]).encode("utf-8")
        idx = int(hashlib.blake2b(gram, digest_size=4).hexdigest(), 16) % dim
        vec[idx] += 1.0
    return vec


def within_group_distinct_n(texts: list[str], n: int = 4, max_tokens: int = 2000) -> float:
    """Pool word n-grams across rollouts in a group and return ``unique / total``."""
    total = 0
    unique: set[tuple[str, ...]] = set()
    for t in texts:
        words = WORD_RE.findall(t.lower())[:max_tokens]
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            unique.add(tuple(words[i : i + n]))
            total += 1
    if total == 0:
        return 0.0
    return float(len(unique)) / float(total)


# ---------------------------------------------------------------------------
# Stateful Step Analyzer (M9, M10, M11, M12 + Alarm Evaluation)
# ---------------------------------------------------------------------------


class DiversityMonitor:
    """Tracks per-step diversity (M9-M11) and cross-epoch memorization (M12)."""

    def __init__(self) -> None:
        self.prompt_seen_count: Counter[int] = Counter()
        self.prompt_verified_hashes: dict[int, set[str]] = defaultdict(set)
        self.baseline_step1: dict[str, float] | None = None

    def process_rows(self, rows: list[dict[str, Any]], step: int) -> tuple[dict[str, float], list[str]]:
        """Compute M9-M12 metrics and alarm strings for one training step."""
        groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for i, row in enumerate(rows):
            gid = row.get("prompt_group")
            if gid is None:
                gid = row.get("prompt_idx", i // 8)
            groups[gid].append(row)

        proof_vendis: list[float] = []
        verif_proof_vendis: list[float] = []
        think_vendis: list[float] = []
        think_distinct4s: list[float] = []

        batch_tactic_counts: Counter[str] = Counter()
        batch_verif_skeletons: list[str] = []

        revisited_groups = 0
        fresh_groups = 0
        revisited_pass_rates: list[float] = []
        fresh_pass_rates: list[float] = []
        revisited_verif_total = 0
        revisited_verif_hash_repeats = 0

        for _gid, g_rows in groups.items():
            # Respect sample_loss_mask if present (exclude masked honest cut-offs / infra errors)
            valid_rows = [
                r for r in g_rows if float(r.get("sample_loss_mask", 1.0)) > 0.5
            ]
            if not valid_rows:
                valid_rows = g_rows

            proof_vecs: list[np.ndarray] = []
            verif_proof_vecs: list[np.ndarray] = []
            think_vecs: list[np.ndarray] = []
            think_texts: list[str] = []

            group_verif_count = 0
            group_verif_hashes: list[str] = []

            for r in valid_rows:
                text = extract_assistant_text(r)
                think, reply = split_think_and_reply(text)
                body = extract_final_lean_body(reply)
                tactics = extract_tactic_sequence(body)
                reward = float(r.get("rewards", r.get("reward", 0.0)))
                # Verified proof has base +1.0 minus at most 0.15/0.25 => reward > 0.0
                # (explicit lean_verified takes precedence when present).
                if "lean_verified" in r:
                    is_verif = float(r["lean_verified"]) > 0.5
                else:
                    is_verif = reward > 0.0

                pvec = tactic_bigram_vector(tactics)
                proof_vecs.append(pvec)
                if think.strip():
                    think_texts.append(think)
                    think_vecs.append(hashed_4gram_vector(think))

                if is_verif:
                    group_verif_count += 1
                    verif_proof_vecs.append(pvec)
                    batch_tactic_counts.update(tactics)
                    skel = normalize_proof_skeleton(body)
                    if skel:
                        batch_verif_skeletons.append(skel)
                    if body:
                        group_verif_hashes.append(normalized_proof_hash(body))

            if len(proof_vecs) >= 2:
                proof_vendis.append(vendi_score_from_vectors(proof_vecs))
            if len(verif_proof_vecs) >= 2:
                verif_proof_vendis.append(vendi_score_from_vectors(verif_proof_vecs))
            if len(think_vecs) >= 2:
                think_vendis.append(vendi_score_from_vectors(think_vecs))
                think_distinct4s.append(within_group_distinct_n(think_texts, n=4))

            # M12: Cross-epoch prompt revisit & exact proof-hash repeat tracking
            pidx_raw = g_rows[0].get("prompt_idx")
            if pidx_raw is not None:
                pidx = int(pidx_raw)
                g_pass = float(group_verif_count) / float(max(len(valid_rows), 1))
                prior_seen = self.prompt_seen_count[pidx]
                if prior_seen > 0:
                    revisited_groups += 1
                    revisited_pass_rates.append(g_pass)
                    prior_hashes = self.prompt_verified_hashes[pidx]
                    for h in group_verif_hashes:
                        revisited_verif_total += 1
                        if h in prior_hashes:
                            revisited_verif_hash_repeats += 1
                else:
                    fresh_groups += 1
                    fresh_pass_rates.append(g_pass)
                self.prompt_seen_count[pidx] += 1
                self.prompt_verified_hashes[pidx].update(group_verif_hashes)

        # M11: Across-batch tactic effective count exp(H_tactic) and skeleton uniqueness
        total_tac = sum(batch_tactic_counts.values())
        if total_tac > 0:
            probs = [c / total_tac for c in batch_tactic_counts.values()]
            tac_entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
            batch_tactic_eff_count = float(math.exp(tac_entropy))
        else:
            batch_tactic_eff_count = 0.0

        unique_skel_ratio = (
            float(len(set(batch_verif_skeletons))) / float(len(batch_verif_skeletons))
            if batch_verif_skeletons
            else 0.0
        )

        metrics: dict[str, float] = {
            "diversity/within_group_proof_vendi": (
                float(np.mean(proof_vendis)) if proof_vendis else 0.0
            ),
            "diversity/within_group_verified_proof_vendi": (
                float(np.mean(verif_proof_vendis)) if verif_proof_vendis else 0.0
            ),
            "diversity/within_group_think_vendi": (
                float(np.mean(think_vendis)) if think_vendis else 0.0
            ),
            "diversity/within_group_think_distinct4": (
                float(np.mean(think_distinct4s)) if think_distinct4s else 0.0
            ),
            "diversity/batch_tactic_eff_count": batch_tactic_eff_count,
            "diversity/batch_unique_proof_skeleton_ratio": unique_skel_ratio,
        }

        total_tracked_groups = revisited_groups + fresh_groups
        if total_tracked_groups > 0:
            metrics["memorization/revisited_prompt_frac"] = (
                float(revisited_groups) / float(total_tracked_groups)
            )
            if revisited_pass_rates and fresh_pass_rates:
                metrics["memorization/revisited_vs_fresh_pass_gap"] = float(
                    np.mean(revisited_pass_rates) - np.mean(fresh_pass_rates)
                )
            if revisited_verif_total > 0:
                metrics["memorization/exact_proof_hash_repeat_rate"] = (
                    float(revisited_verif_hash_repeats) / float(revisited_verif_total)
                )

        if self.baseline_step1 is None:
            self.baseline_step1 = dict(metrics)

        alarms = self._check_alarms(metrics, step)
        return metrics, alarms

    def _check_alarms(self, m: dict[str, float], step: int) -> list[str]:
        alarms: list[str] = []
        base = self.baseline_step1 or {}
        if m["diversity/within_group_proof_vendi"] > 0 and m["diversity/within_group_proof_vendi"] < 1.8:
            alarms.append(f"M9_PROOF_VENDI_LOW({m['diversity/within_group_proof_vendi']:.2f}<1.8)")
        if (
            m["diversity/within_group_verified_proof_vendi"] > 0
            and m["diversity/within_group_verified_proof_vendi"] < 1.3
        ):
            alarms.append(
                f"M9_VERIF_PROOF_VENDI_LOW({m['diversity/within_group_verified_proof_vendi']:.2f}<1.3)"
            )
        if m["diversity/within_group_think_vendi"] > 0 and m["diversity/within_group_think_vendi"] < 2.0:
            alarms.append(f"M10_THINK_VENDI_LOW({m['diversity/within_group_think_vendi']:.2f}<2.0)")
        if (
            m["diversity/within_group_think_distinct4"] > 0
            and m["diversity/within_group_think_distinct4"] < 0.35
        ):
            alarms.append(
                f"M10_THINK_DISTINCT4_LOW({m['diversity/within_group_think_distinct4']:.3f}<0.35)"
            )
        base_tac = base.get("diversity/batch_tactic_eff_count", 0.0)
        if step > 1 and base_tac > 0 and m["diversity/batch_tactic_eff_count"] < 0.65 * base_tac:
            alarms.append(
                f"M11_TACTIC_MONOCULTURE({m['diversity/batch_tactic_eff_count']:.2f}<0.65*{base_tac:.2f})"
            )
        if m.get("memorization/revisited_vs_fresh_pass_gap", 0.0) > 0.08:
            alarms.append(
                f"M12_REVISIT_PASS_GAP({m['memorization/revisited_vs_fresh_pass_gap']:+.3f}>+0.08)"
            )
        if m.get("memorization/exact_proof_hash_repeat_rate", 0.0) > 0.35:
            alarms.append(
                f"M12_PROOF_HASH_REPEAT({m['memorization/exact_proof_hash_repeat_rate']:.3f}>0.35)"
            )
        return alarms


def _discover_step_files(log_dir: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for path in glob.glob(os.path.join(log_dir, "**", "train_data_step*.jsonl"), recursive=True):
        m = STEP_FILE_RE.search(os.path.basename(path))
        if m:
            found.append((int(m.group(1)), path))
    found.sort(key=lambda x: x[0])
    return found


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute M9-M12 Lean 4 diversity & memorization metrics from train_data_step*.jsonl."
    )
    parser.add_argument("log_dir", help="Run log directory containing train_data_step*.jsonl files")
    parser.add_argument("--watch", action="store_true", help="Continuously poll for new step dumps")
    parser.add_argument("--poll-interval", type=float, default=30.0, help="Watch poll interval in seconds")
    parser.add_argument("--out-jsonl", default=None, help="Output JSONL path (default: <log_dir>/diversity_metrics.jsonl)")
    parser.add_argument("--wandb-project", default=None, help="Optional W&B project to log metrics into")
    parser.add_argument("--wandb-entity", default=None, help="Optional W&B entity")
    parser.add_argument("--wandb-run-id", default=None, help="Optional W&B run ID (resume='allow')")
    args = parser.parse_args()

    out_path = args.out_jsonl or os.path.join(args.log_dir, "diversity_metrics.jsonl")
    wb_run = None
    if args.wandb_project:
        import wandb  # type: ignore[import-not-found]

        wb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            id=args.wandb_run_id,
            resume="allow",
        )

    monitor = DiversityMonitor()
    processed_steps: set[int] = set()

    def _scan_once() -> int:
        count = 0
        for step, path in _discover_step_files(args.log_dir):
            if step in processed_steps:
                continue
            # When watching live, ensure file size is stable before reading.
            if args.watch:
                sz1 = os.path.getsize(path)
                time.sleep(0.5)
                if os.path.getsize(path) != sz1 or sz1 == 0:
                    continue
            t0 = time.perf_counter()
            rows = _load_jsonl(path)
            if not rows:
                continue
            metrics, alarms = monitor.process_rows(rows, step)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            processed_steps.add(step)
            count += 1

            record = {"step": step, "num_rows": len(rows), "metrics": metrics, "alarms": alarms}
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "a", encoding="utf-8") as fout:
                fout.write(json.dumps(record) + "\n")

            if wb_run is not None:
                wb_run.log(metrics, step=step)

            alarm_str = f" | ALARMS: {', '.join(alarms)}" if alarms else ""
            print(
                f"[diversity step={step:03d}] rows={len(rows)} ({elapsed_ms:.0f}ms) "
                f"proof_vendi={metrics['diversity/within_group_proof_vendi']:.2f} "
                f"verif_vendi={metrics['diversity/within_group_verified_proof_vendi']:.2f} "
                f"think_vendi={metrics['diversity/within_group_think_vendi']:.2f} "
                f"d4={metrics['diversity/within_group_think_distinct4']:.3f} "
                f"tac_eff={metrics['diversity/batch_tactic_eff_count']:.2f} "
                f"skel_uniq={metrics['diversity/batch_unique_proof_skeleton_ratio']:.3f}"
                f"{alarm_str}",
                flush=True,
            )
        return count

    try:
        if not args.watch:
            n = _scan_once()
            if n == 0:
                print(f"No train_data_step*.jsonl files found under {args.log_dir}", file=sys.stderr)
                sys.exit(1)
        else:
            while True:
                _scan_once()
                time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        pass
    finally:
        if wb_run is not None:
            wb_run.finish()


if __name__ == "__main__":
    main()
