# Two-Stage miniF2F Decontamination Pipeline (`experts/lean/scripts/decontam/`)

Decontaminates a Lean 4 RL training dataset (e.g. `formalmathatepfl/rl_data` verified on Lean `v4.36.0`) against `miniF2F` (`valid` + `test`, 486 unique problems) using the two-stage retrieve-and-judge protocol (`NeMo-Skills` / `lm-sys/llm-decontaminator`), optionally cross-checked with deterministic Lean 4 `BEq+` (Poiroux et al., EMNLP 2025).

## Why Two-Stage Instead of Exact Formal Dedup Alone?

Exact formal string deduplication misses independent autoformalizations (`OMR_problem_*`, `lean_workbook*`, `main_*`, `theorem_*`) that change domain types (`ℚ` vs `ℝ`), binder styles (`{x y z}` vs `(x y z)`), inequality orientation (`≥` vs `≤`), redundant hypotheses, or wording (`"Angela"` → `"Manjul"`).

- **Stage 1 (`stage1_retrieve_candidates.py`):** High-recall retrieval unioning standard **8-gram** informal overlap (`s1` / `open-r1`, `df <= 25`), short-problem substring matching, informal unigram+bigram TF-IDF cosine (`top-2` per miniF2F problem + threshold), canonicalized formal Lean 4 8-grams/TF-IDF + exact conclusions, and rare numeric-literal fingerprints. Outputs both the raw union and curated high-recall shortlist (`1,447` pairs on `train_mixed.v436`).
- **Stage 2 (`stage2_ollama_judge.py`):** Semantic mathematical equivalence judge reading *both* informal doc-comments and formal Lean 4 code via Ollama Cloud (`deepseek-v4-pro:cloud`, `num_predict=8192`, strict `content`-only JSON parsing, resumable JSONL output), classifying each pair into `EXACT_DUPLICATE`, `NEAR_VARIANT`, or `DISTINCT`.
- **Optional Formal Cross-Check (`run_beq_plus.py` + `run_beq_plus.sbatch`):** Deterministic Lean `v4.36.0` `BEq+` over 128 warm Kimina REPLs (~46 s for `1,447` pairs) using `#print axioms __beq_tgt` to require genuine use of `__beq_src` with zero `sorryAx`.
- **Filter (`apply_decontam_filter.py`):** Drops confirmed `EXACT_DUPLICATE` and `NEAR_VARIANT` training rows by `uuid`, backing up the original dataset and emitting a full dropped-row audit log.

## Verified Results on `train_mixed.v436.jsonl` (`36,995` → `36,888`)

| Stage | Count |
|---|---:|
| Input `train_mixed.v436.jsonl` (Lean `v4.36.0`-verified) | `36,995` |
| Stage 1 curated high-recall candidates (`vs. 486 unique miniF2F`) | `1,447` pairs (`1,268` unique train rows) |
| Stage 2 (`deepseek-v4-pro:cloud`) confirmed leaks dropped | **`107` rows** (`41` `EXACT_DUPLICATE` + `66` `NEAR_VARIANT`, protecting `35` `test` + `37` `valid` unique miniF2F problems) |
| `BEq+` cross-check (`7 / 7` genuine formal duplicates matched) | `100%` agreement (`deepseek-v4-pro` caught all `7` + `100` additional leaks missed by formal tactics) |
| **Final decontaminated `train_mixed.v436.jsonl`** | **`36,888` rows** (`100.0%` single Kimina header `'import Mathlib\nimport Aesop'`) |

## Usage

```bash
# 1. Stage 1 high-recall retrieval (Clariden compute node, ~23 s)
python3 experts/lean/scripts/decontam/stage1_retrieve_candidates.py \
    --train "${SCRATCH}/lean-v436/data/train_mixed.v436.jsonl" \
    --val   "${SCRATCH}/lean-v436/data/minif2f-corrected-x2.v436.jsonl" \
    --out-raw     "${SCRATCH}/lean-v436/data/stage1_decontam_candidates.jsonl" \
    --out-curated "${SCRATCH}/lean-v436/data/stage1_curated_candidates.jsonl" \
    --out-summary "${SCRATCH}/lean-v436/data/stage1_decontam_summary.json"

# 2. Stage 2 semantic judge (Ollama Pro / Cloud, concurrency=3)
python3 experts/lean/scripts/decontam/stage2_ollama_judge.py \
    --input  stage1_curated_candidates.jsonl \
    --output stage2_judgments_v4pro.jsonl \
    --model  deepseek-v4-pro:cloud \
    --concurrency 3

# 3. Optional deterministic BEq+ cross-check (Clariden 1 node, ~1.5 min incl. staging)
sbatch experts/lean/scripts/decontam/run_beq_plus.sbatch

# 4. Apply confirmed drops with full audit log
python3 experts/lean/scripts/decontam/apply_decontam_filter.py \
    --train     "${SCRATCH}/lean-v436/data/train_mixed.v436.jsonl" \
    --judgments "${SCRATCH}/lean-v436/data/stage2_judgments_v4pro.jsonl" \
    --beq       "${SCRATCH}/lean-v436/data/stage2_beq_plus_results.jsonl" \
    --out-dropped  "${SCRATCH}/lean-v436/data/train_mixed.v436.decontam_dropped.jsonl" \
    --out-manifest "${SCRATCH}/lean-v436/data/decontam_drop_manifest.json"
```
