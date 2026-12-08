#!/usr/bin/env python3
"""Stage 1 High-Recall Retrieval for miniF2F Decontamination.

Unions 4 complementary high-recall retrieval channels (zero blind deletion — Stage 1 only
shortlists candidate pairs for Stage 2 LLM-as-a-Judge semantic equivalence verification):
  1. Informal 8-gram word overlap (s1 / open-r1 standard, df <= 25; + short-problem <=7-word match)
  2. Informal unigram+bigram TF-IDF cosine (top-2 per miniF2F problem >= 0.38, or any pair >= 0.52)
  3. Canonicalized formal Lean 4 retrieval (8-gram df <= 20, formal bigram TF-IDF cosine top-2 >= 0.48
     or any >= 0.62, plus exact normalized conclusion >= 6 tokens with Jaccard >= 0.45)
  4. Distinctive rare-number fingerprint (>= 3 rare numbers with at least one >= 35, df <= 50)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

DOC_COMMENT_RE = re.compile(r"/--(.*?)(?:--/|-/)", re.DOTALL)
LATEX_NOISE_RE = re.compile(
    r"\\(?:textbf|text|mathrm|mathbb|mathcal|left|right|qquad|quad|displaystyle|cdot|times|ldots|dots|cdots|align\*?|begin|end)\b"
)
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
LEAN_TOK_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_'.₀-₉]*|[0-9]+(?:\.[0-9]+)?|:=|=>|->|→|↔|≤|≥|≠|∀|∃|∑|∏|∈|∧|∨|¬|[+\-*/^=<>|]"
)
NUM_RE = re.compile(r"\b\d+\b")

INF_STOP = {
    "the", "a", "an", "of", "to", "is", "in", "for", "and", "that", "be", "let", "if",
    "find", "what", "show", "prove", "value", "number", "numbers", "integer", "integers",
    "real", "positive", "such", "all", "are", "with", "then", "it", "answer", "compute",
    "determine", "calculate", "following", "problem", "equals", "equal", "sum", "product",
    "given", "suppose", "where", "we", "have", "by", "or", "on", "as", "at", "from", "this",
}

LEAN_KW = {
    "theorem", "lemma", "by", "sorry", "in", "let", "have", "fun", "match", "with", "if", "then", "else",
    "Nat", "Int", "Real", "Complex", "Rat", "ℝ", "ℕ", "ℤ", "ℂ", "ℚ", "Prop", "Type", "Finset", "Set",
    "BigOperators", "range", "Icc", "Ico", "Ioo", "sum", "prod", "abs", "sqrt", "Prime", "Even", "Odd",
    "div", "mod", "pow", "log", "exp", "sin", "cos", "tan", "pi", "Real.sqrt", "Real.pi", "Real.log",
    "Nat.Prime", "Nat.gcd", "Nat.lcm", "Nat.factorial", "Complex.I", "Finset.range", "Finset.Icc",
    "Finset.Ico", "Finset.sum", "Finset.prod", "Finset.card", "Finset.filter", "Real.rpow",
}

COMMON_NUMS = {str(i) for i in range(13)} | {"100", "21", "22", "23", "31", "32", "33"}


def extract_informal(inp: str) -> str:
    m = DOC_COMMENT_RE.search(inp)
    if not m:
        return ""
    s = m.group(1)
    s = re.sub(r"Show that it is.*", "", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"The answer is.*", "", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"\\textbf\{\([A-E]\)\}.*", "", s, flags=re.DOTALL)
    s = re.sub(r"\\text\{\([A-E]\)\}.*", "", s, flags=re.DOTALL)
    return s.strip()


def informal_words(text: str) -> list[str]:
    s = text.lower()
    s = LATEX_NOISE_RE.sub(" ", s)
    return [t for t in NON_ALNUM_RE.split(s) if t]


def ngrams(toks: list[str], n: int) -> set[tuple[str, ...]]:
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def formal_canon_tokens(stmt: str) -> list[str]:
    s = re.sub(r"\b(?:theorem|lemma)\s+[A-Za-z0-9_'.]+", "theorem _T", stmt)
    s = re.sub(r":=\s*by\s*$", "", s.strip())
    raw = LEAN_TOK_RE.findall(s)
    out = []
    for t in raw:
        if t in ("theorem", "_T", "by", "sorry"):
            continue
        if t in ("ℝ", "ℚ", "Real", "Rat"):
            out.append("NUM_R")
        elif t in ("ℕ", "ℤ", "Nat", "Int"):
            out.append("NUM_Z")
        elif t in ("≥", "≤"):
            out.append("INEQ")
        elif t in (">", "<"):
            out.append("SINEQ")
        elif re.fullmatch(r"h[0-9₀-₉'_]*", t):
            out.append("H")
        elif re.fullmatch(r"[a-z][0-9₀-₉']*", t) and t not in LEAN_KW:
            out.append("V")
        else:
            out.append(t)
    return out


def formal_conclusion(stmt: str) -> str:
    s = re.sub(r":=\s*by\s*$", "", stmt.strip())
    depth = 0
    last_colon = -1
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            last_colon = i
    return s[last_colon + 1 :].strip() if last_colon != -1 else s


def build_tfidf_feats(toks: list[str], stop: set[str]) -> Counter[str]:
    feats: Counter[str] = Counter()
    content = [t for t in toks if t not in stop and (len(t) >= 2 or t.isdigit())]
    for t in content:
        feats[f"u:{t}"] += 1
    for i in range(len(toks) - 1):
        feats[f"b:{toks[i]}_{toks[i+1]}"] += 1
    return feats


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 high-recall retrieval for miniF2F decontamination.")
    ap.add_argument("--train", type=Path, required=True, help="Input training JSONL (ResponseDataset schema)")
    ap.add_argument("--val", type=Path, required=True, help="Benchmark validation JSONL (miniF2F)")
    ap.add_argument("--out-raw", type=Path, required=True, help="Output raw union candidate pairs JSONL")
    ap.add_argument("--out-curated", type=Path, required=True, help="Output curated Stage-1 shortlist JSONL")
    ap.add_argument("--out-summary", type=Path, required=True, help="Output summary JSON")
    args = ap.parse_args()

    t0 = time.monotonic()
    train_rows = [json.loads(l) for l in args.train.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows_raw = [json.loads(l) for l in args.val.read_text(encoding="utf-8").splitlines() if l.strip()]

    val_by_name: dict[str, dict] = {}
    for r in val_rows_raw:
        if r["theorem_name"] not in val_by_name:
            val_by_name[r["theorem_name"]] = r
    val_rows = list(val_by_name.values())
    n_tr, n_val = len(train_rows), len(val_rows)
    print(f"[stage1] Loaded {n_tr} train rows and {n_val} unique benchmark rows", flush=True)

    tr_inf_words: list[list[str]] = []
    tr_inf_8g: list[set[tuple[str, ...]]] = []
    tr_inf_feats: list[Counter[str]] = []
    tr_form_toks: list[list[str]] = []
    tr_form_8g: list[set[tuple[str, ...]]] = []
    tr_form_feats: list[Counter[str]] = []
    tr_conc: list[str] = []
    tr_rare_nums: list[set[str]] = []

    df_inf_8g: Counter[tuple[str, ...]] = Counter()
    df_inf_feat: Counter[str] = Counter()
    df_form_8g: Counter[tuple[str, ...]] = Counter()
    df_form_feat: Counter[str] = Counter()
    df_num: Counter[str] = Counter()

    for r in train_rows:
        inf = extract_informal(r["input"])
        iw = informal_words(inf)
        i8 = ngrams(iw, 8)
        ifeat = build_tfidf_feats(iw, INF_STOP)

        ft = formal_canon_tokens(r["formal_statement"])
        f8 = ngrams(ft, 8)
        ffeat = build_tfidf_feats(ft, set())

        conc_toks = formal_canon_tokens(formal_conclusion(r["formal_statement"]))
        cnorm = " ".join(conc_toks) if len(conc_toks) >= 6 else ""

        nums = {n for n in NUM_RE.findall(r["formal_statement"] + " " + inf) if n not in COMMON_NUMS and len(n) >= 2}

        tr_inf_words.append(iw)
        tr_inf_8g.append(i8)
        tr_inf_feats.append(ifeat)
        tr_form_toks.append(ft)
        tr_form_8g.append(f8)
        tr_form_feats.append(ffeat)
        tr_conc.append(cnorm)
        tr_rare_nums.append(nums)

        for g in i8:
            df_inf_8g[g] += 1
        for f in ifeat:
            df_inf_feat[f] += 1
        for g in f8:
            df_form_8g[g] += 1
        for f in ffeat:
            df_form_feat[f] += 1
        for num in nums:
            df_num[num] += 1

    inf_idf = {f: math.log((n_tr + 1) / (df + 1)) + 1.0 for f, df in df_inf_feat.items()}
    form_idf = {f: math.log((n_tr + 1) / (df + 1)) + 1.0 for f, df in df_form_feat.items()}

    val_inf_8g_idx: dict[tuple[str, ...], list[int]] = defaultdict(list)
    val_short_inf: list[tuple[int, str]] = []
    val_inf_feat_idx: dict[str, list[tuple[int, float]]] = defaultdict(list)
    val_inf_norms: list[float] = []
    val_form_8g_idx: dict[tuple[str, ...], list[int]] = defaultdict(list)
    val_form_feat_idx: dict[str, list[tuple[int, float]]] = defaultdict(list)
    val_form_norms: list[float] = []
    val_form_sets: list[set[str]] = []
    val_conc_idx: dict[str, list[int]] = defaultdict(list)
    val_num_idx: dict[str, list[int]] = defaultdict(list)
    val_infs: list[str] = []

    for vi, r in enumerate(val_rows):
        inf = extract_informal(r["input"])
        val_infs.append(inf)
        iw = informal_words(inf)
        if 3 <= len(iw) < 8:
            val_short_inf.append((vi, " ".join(iw)))
        for g in ngrams(iw, 8):
            val_inf_8g_idx[g].append(vi)

        ifeat = build_tfidf_feats(iw, INF_STOP)
        inorm_sq = 0.0
        for f, cnt in ifeat.items():
            w = (1.0 + math.log(cnt)) * inf_idf.get(f, math.log(n_tr + 1) + 1.0)
            inorm_sq += w * w
            val_inf_feat_idx[f].append((vi, w))
        val_inf_norms.append(math.sqrt(inorm_sq) or 1.0)

        ft = formal_canon_tokens(r["formal_statement"])
        val_form_sets.append(set(ft))
        for g in ngrams(ft, 8):
            val_form_8g_idx[g].append(vi)

        ffeat = build_tfidf_feats(ft, set())
        fnorm_sq = 0.0
        for f, cnt in ffeat.items():
            w = (1.0 + math.log(cnt)) * form_idf.get(f, math.log(n_tr + 1) + 1.0)
            fnorm_sq += w * w
            val_form_feat_idx[f].append((vi, w))
        val_form_norms.append(math.sqrt(fnorm_sq) or 1.0)

        conc_toks = formal_canon_tokens(formal_conclusion(r["formal_statement"]))
        if len(conc_toks) >= 6:
            val_conc_idx[" ".join(conc_toks)].append(vi)

        nums = {n for n in NUM_RE.findall(r["formal_statement"] + " " + inf) if n not in COMMON_NUMS and len(n) >= 2}
        for num in nums:
            if df_num.get(num, 0) <= 50:
                val_num_idx[num].append(vi)

    pair_reasons: dict[tuple[int, int], dict] = defaultdict(lambda: {"channels": [], "scores": {}})
    val_inf_top: list[list[tuple[float, int]]] = [[] for _ in range(n_val)]
    val_form_top: list[list[tuple[float, int]]] = [[] for _ in range(n_val)]

    for ti in range(n_tr):
        c1_hits: Counter[int] = Counter()
        for g in tr_inf_8g[ti]:
            if df_inf_8g[g] <= 25 and g in val_inf_8g_idx:
                for vi in val_inf_8g_idx[g]:
                    c1_hits[vi] += 1
        for vi, cnt in c1_hits.items():
            rec = pair_reasons[(ti, vi)]
            rec["channels"].append("inf_8gram")
            rec["scores"]["inf_8gram_shared"] = cnt

        if tr_inf_words[ti]:
            t_str = " ".join(tr_inf_words[ti])
            for vi, v_str in val_short_inf:
                if v_str in t_str or (len(tr_inf_words[ti]) >= 3 and t_str in v_str):
                    rec = pair_reasons[(ti, vi)]
                    rec["channels"].append("inf_short_sub")
                    rec["scores"]["inf_short_sub"] = 1

        ifeat = tr_inf_feats[ti]
        if len(ifeat) >= 3:
            dots: dict[int, float] = defaultdict(float)
            tnorm_sq = 0.0
            for f, cnt in ifeat.items():
                w = (1.0 + math.log(cnt)) * inf_idf.get(f, 1.0)
                tnorm_sq += w * w
                for vi, vw in val_inf_feat_idx.get(f, ()):
                    dots[vi] += w * vw
            tnorm = math.sqrt(tnorm_sq) or 1.0
            for vi, dot in dots.items():
                cos = dot / (tnorm * val_inf_norms[vi])
                if cos >= 0.38:
                    val_inf_top[vi].append((cos, ti))
                if cos >= 0.52:
                    rec = pair_reasons[(ti, vi)]
                    rec["channels"].append("inf_tfidf")
                    rec["scores"]["inf_tfidf"] = round(cos, 4)

        c3_hits: Counter[int] = Counter()
        for g in tr_form_8g[ti]:
            if df_form_8g[g] <= 20 and g in val_form_8g_idx:
                for vi in val_form_8g_idx[g]:
                    c3_hits[vi] += 1
        for vi, cnt in c3_hits.items():
            if cnt >= 2:
                rec = pair_reasons[(ti, vi)]
                rec["channels"].append("form_8gram")
                rec["scores"]["form_8gram_shared"] = cnt

        ffeat = tr_form_feats[ti]
        if len(ffeat) >= 4:
            dots = defaultdict(float)
            tnorm_sq = 0.0
            for f, cnt in ffeat.items():
                w = (1.0 + math.log(cnt)) * form_idf.get(f, 1.0)
                tnorm_sq += w * w
                for vi, vw in val_form_feat_idx.get(f, ()):
                    dots[vi] += w * vw
            tnorm = math.sqrt(tnorm_sq) or 1.0
            for vi, dot in dots.items():
                cos = dot / (tnorm * val_form_norms[vi])
                if cos >= 0.48:
                    val_form_top[vi].append((cos, ti))
                if cos >= 0.62:
                    rec = pair_reasons[(ti, vi)]
                    rec["channels"].append("form_tfidf")
                    rec["scores"]["form_tfidf"] = round(cos, 4)

        cn = tr_conc[ti]
        if cn and cn in val_conc_idx:
            tset = set(tr_form_toks[ti])
            for vi in val_conc_idx[cn]:
                fj = len(tset & val_form_sets[vi]) / max(1, len(tset | val_form_sets[vi]))
                if fj >= 0.45:
                    rec = pair_reasons[(ti, vi)]
                    rec["channels"].append("exact_conc")
                    rec["scores"]["conc_fj"] = round(fj, 4)

        rnums = [n for n in tr_rare_nums[ti] if df_num.get(n, 0) <= 50 and n in val_num_idx]
        if len(rnums) >= 3:
            ncnt: dict[int, list[str]] = defaultdict(list)
            for num in rnums:
                for vi in val_num_idx[num]:
                    ncnt[vi].append(num)
            for vi, shared_list in ncnt.items():
                if len(shared_list) >= 3 and any(int(x) >= 35 for x in shared_list):
                    rec = pair_reasons[(ti, vi)]
                    rec["channels"].append("rare_nums")
                    rec["scores"]["rare_nums"] = sorted(shared_list)

    for vi in range(n_val):
        if val_inf_top[vi]:
            val_inf_top[vi].sort(reverse=True)
            for cos, ti in val_inf_top[vi][:2]:
                rec = pair_reasons[(ti, vi)]
                if "inf_tfidf_top2" not in rec["channels"]:
                    rec["channels"].append("inf_tfidf_top2")
                rec["scores"]["inf_tfidf"] = max(rec["scores"].get("inf_tfidf", 0.0), round(cos, 4))
        if val_form_top[vi]:
            val_form_top[vi].sort(reverse=True)
            for cos, ti in val_form_top[vi][:2]:
                rec = pair_reasons[(ti, vi)]
                if "form_tfidf_top2" not in rec["channels"]:
                    rec["channels"].append("form_tfidf_top2")
                rec["scores"]["form_tfidf"] = max(rec["scores"].get("form_tfidf", 0.0), round(cos, 4))

    by_train: dict[int, list[tuple[float, int, dict]]] = defaultdict(list)
    for (ti, vi), rec in pair_reasons.items():
        ch = set(rec["channels"])
        priority = (
            (3.0 if "inf_8gram" in ch else 0.0)
            + (2.5 if "inf_short_sub" in ch else 0.0)
            + (2.5 if "form_8gram" in ch else 0.0)
            + (2.0 if "exact_conc" in ch else 0.0)
            + (2.0 if "rare_nums" in ch else 0.0)
            + rec["scores"].get("inf_tfidf", 0.0) * 2.0
            + rec["scores"].get("form_tfidf", 0.0) * 2.0
        )
        by_train[ti].append((priority, vi, rec))

    candidates = []
    channel_counts: Counter[str] = Counter()
    for ti, items in sorted(by_train.items()):
        items.sort(key=lambda x: -x[0])
        tr = train_rows[ti]
        t_inf = extract_informal(tr["input"])
        for prio, vi, rec in items[:2]:
            vr = val_rows[vi]
            ch_list = sorted(set(rec["channels"]))
            for c in ch_list:
                channel_counts[c] += 1
            candidates.append({
                "pair_id": f"{ti}__{vr['theorem_name']}",
                "priority": round(prio, 4),
                "channels": ch_list,
                "scores": rec["scores"],
                "train_idx": ti,
                "train_uuid": tr["uuid"],
                "train_theorem_name": tr["theorem_name"],
                "train_informal": t_inf,
                "train_formal": tr["formal_statement"].strip(),
                "val_split": vr["split"],
                "val_theorem_name": vr["theorem_name"],
                "val_informal": val_infs[vi],
                "val_formal": vr["formal_statement"].strip(),
            })

    candidates.sort(key=lambda x: -x["priority"])
    args.out_raw.parent.mkdir(parents=True, exist_ok=True)
    with args.out_raw.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Curated shortlist: drop only low-priority boilerplate formal-hypothesis matches
    curated = [
        c for c in candidates
        if (not set(c["channels"]).issubset({"form_8gram", "form_tfidf"}))
        or c["scores"].get("form_tfidf", 0.0) >= 0.78
        or c["scores"].get("form_8gram_shared", 0) >= 8
    ]
    with args.out_curated.open("w", encoding="utf-8") as f:
        for c in curated:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    summary = {
        "train_total": n_tr,
        "val_unique": n_val,
        "raw_candidate_pairs": len(candidates),
        "curated_candidate_pairs": len(curated),
        "curated_unique_train_rows": len({c["train_idx"] for c in curated}),
        "channel_counts_raw": dict(channel_counts),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
