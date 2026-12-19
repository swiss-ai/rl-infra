# Multi-Turn Educational Chat RL (`experts/chat/scripts/educational/`)

Data builders, prompt templates, and tests for multi-turn GRPO training of the Apertus 2 chat expert
against persona-driven simulated learners (`experts/chat/dev/educational-v1.yaml`, native NeMo-RL
environment `env_name: tutoring` via patch `0068`).

## High-Level Approach

Rather than training on static single-turn prompts, the policy model trains interactively across
**up to 8 turns** in **default assistant mode** (no special tutoring system prompt) so multi-turn
gains transfer directly to general chat:

- **Dynamic persona-driven user simulation:** Gemma-4-26B-A4B-it role-plays diverse learners sampled
  from `nvidia/Nemotron-Personas-USA` with OCEAN behavioral profiles (patience, verbosity, technical
  literacy), incremental vs. upfront disclosure, interaction styles (cooperative through
  confrontational/frustrated), per-turn in-character gating, and natural early stopping once
  satisfied (from turn 3).
- **Grounded, domain-balanced data mix (`en_US`):**
  - **Open-ended conceptual discussions** (`subjects_textbook_en_US.json`): **1,739 textbook sections
    and concepts** extracted from 4 textbooks via `book2dial` (Business, Statistics,
    Physics, Psychology — each paired with a concise factual reference for accuracy grading, with no
    definition leaked to the learner) plus 40 general educational/everyday subjects from NVIDIA
    UserSim (`subjects_en_US.json`), sampled evenly across all 5 domains.
  - **Math problems** (`dmacjam/eduardoRL-transfer-dataset`): decontaminated against
    `sft-data-apertus2` (`general` + `stem` eval benchmarks), with reference answers passed to the
    judge for accuracy grading.
  - **Optional school-stage curriculum slice** (`build_mathfish_data.py`, `allenai/mathfish` +
    `allenai/achieve-the-core`, both **ODC-By 1.0**): maps K-12 math problems and conceptual skills
    to universal/European **ISCED 1–3 age bands** (primary ages 9–11, lower secondary 12–14, upper
    secondary 15–17) with zero US Common Core codes exposed. Uses the prerequisite DAG (`progress
    from` / `progress to` / `related`) to synthesize clean student personas, drive realistic
    mid-conversation pushback when explanations exceed the student's level, and pass out-of-scope
    method boundaries to the judge.
  - Default ratio with `--mathfish-dir` (**70 / 15 / 10 / 5**): `--problem-ratio 0.20`,
    `--mathfish-ratio 0.05`, `--curriculum-subject-ratio 0.10` → **70%** textbook + general
    subjects, **15%** Eduardo math problems, **10%** Achieve-the-Core conceptual math skills, and
    **5%** Mathfish ISCED 1–3 problems (all ratios are fractions of total rows; without
    `--mathfish-dir`, `--problem-ratio` splits Eduardo math vs. textbook + general subjects).
- **Continuous multi-axis reward (anti-saturation & anti-bloat):** At episode end, Gemma-4 scores
  the full conversation via deterministic first-token `logprob` expected values over `1..5` across
  6 axes (`helpfulness`, `accuracy`, `coherence`, `pedagogical_quality`, `response_conciseness`,
  `personalization`). Truncated/cut-off policy turns receive `0`, while learner-gate or
  infrastructure failures are masked out of the loss and GRPO group baseline.

## Round 2 Pilot Results (Chonk SFT v0.3 -> `step_60`)

60 steps of English-only multi-turn educational RL transferred strongly to deterministic,
zero-judge instruction-following benchmarks while cutting response length by 25–49% and preserving
math accuracy (`evals-post-train@3e62f5b`, reasoning effort `high`, vs. official Chonk v0.3):

| Benchmark | Metric | Items | `n` | Chonk v0.3 | Expert (`step_60`) | Delta |
|---|---|---:|---:|---:|---:|---:|
| **Multi-IF (3 turns, 8 langs)** | `overall` | 4,501 | 1 | 61.6 | **75.4** *(82.7 EN)* | **+13.8** |
| **IFBench** | `loose acc (mean@4)` | 300 | 4 | 45.8 | **55.4** | **+9.6** |
| **IFEval** | `loose acc (mean@4)` | 541 | 4 | 82.9 | **86.9** | **+4.0** |
| **GSM8K Platinum** | `exact_match (mean@4)` | 1,209 | 4 | 96.8 | 96.3 | −0.5 |
| **MATH-500** *(dev)* | `math_verify (mean@4)` | 500 | 4 | 94.3 | 94.3 | +0.0 |
| **`educational-val`** *(native env)* | 6-axis `logprob` `[0,1]` | 400 | 1 | 0.228 | **0.699** | **+0.471** |

- Native multi-turn Turn-2+ cut-offs dropped from `~49%` to `0.25%` (`65%` learner-satisfied).
- On `Multi-IF (3 turns)`, English-only RL transferred across all 8 languages (EN `82.7`, IT `80.0`,
  PT `78.1`, ES `76.8`, FR `75.4`, RU `69.3`, ZH `68.4`, HI `66.2`).

## Files

| File | Purpose |
|---|---|
| `build_textbook_subjects.py` | Builds `subjects_textbook_en_US.json` from `book2dial` (or hierarchical textbook) JSONs + `subjects_en_US.json`. |
| `build_mathfish_data.py` | Builds globally/EU-framed ISCED 1–3 math problems and conceptual subjects from `allenai/mathfish` + `allenai/achieve-the-core` with prerequisite/out-of-scope context. |
| `prepare_educational.py` | Pairs decontaminated math problems and domain-balanced subjects with adult or school-student personas and OCEAN profiles (`{train,val}_specs.jsonl`). |
| `make_openers.py` | Precomputes gated opening user messages against a served Gemma-4 endpoint so all 8 GRPO rollouts share an identical opener (`{train,val}.jsonl`). |
| `behavioral.py` | Self-contained (stdlib-only) OCEAN behavioral, disclosure, interaction-style, and frustration helpers. |
| `prompts/` | Learner, gate, early-stop, frustration, and trajectory-judge prompt templates + `axes.json`. |
| `test_educational_scripts.py` | Unit tests covering spec generation, domain-balanced sampling, textbook extraction, decontamination, and opener gating. |

## Quickstart

1. **(Optional) Rebuild textbook + UserSim subjects and/or Mathfish + Achieve-the-Core curriculum slice:**
   ```bash
   python3 experts/chat/scripts/educational/build_textbook_subjects.py \
       --out experts/chat/scripts/educational/subjects_textbook_en_US.json
   python3 experts/chat/scripts/educational/build_mathfish_data.py \
       ${RL_DATA_DIR}/chat-rl/educational/mathfish
   ```
2. **Build decontaminated specs (`14k` train / `400` val):**
   ```bash
   python3 experts/chat/scripts/educational/prepare_educational.py \
       ${RL_DATA_DIR}/chat-rl/educational \
       --subjects-file experts/chat/scripts/educational/subjects_textbook_en_US.json \
       --mathfish-dir ${RL_DATA_DIR}/chat-rl/educational/mathfish \
       --sft-data-dir ../sft-data-apertus2 \
       --benchmarks-root /path/to/benchmarks_apertus2
   ```
3. **Precompute gated opening user messages** (against a served Gemma-4 endpoint):
   ```bash
   python3 experts/chat/scripts/educational/make_openers.py \
       ${RL_DATA_DIR}/chat-rl/educational/train_specs.jsonl \
       ${RL_DATA_DIR}/chat-rl/educational/train.jsonl \
       --base-url http://<host>:8000/v1 \
       --model ${SCRATCH}/models/gemma-4-26B-A4B-it
   python3 experts/chat/scripts/educational/make_openers.py \
       ${RL_DATA_DIR}/chat-rl/educational/val_specs.jsonl \
       ${RL_DATA_DIR}/chat-rl/educational/val.jsonl \
       --base-url http://<host>:8000/v1 \
       --model ${SCRATCH}/models/gemma-4-26B-A4B-it
   ```
4. **Run tests & training:**
   ```bash
   uv run --with pytest --with aiohttp pytest -v experts/chat/scripts/educational/test_educational_scripts.py
   DRY_RUN=1 bash run.sh experts/chat/dev/educational-v1.yaml
   DEBUG=1   bash run.sh experts/chat/dev/educational-v1.yaml
   bash run.sh experts/chat/dev/educational-v1.yaml
   ```

## Attribution & Licenses

- `behavioral.py`, `subjects_en_US.json`, and `prompts/` are adapted from
  [NVIDIA NeMo UserSim](https://github.com/NVIDIA-NeMo/UserSim) (`general_educational` probe,
  **Apache-2.0**).
- `subjects_textbook_en_US.json` incorporates textbook metadata extracted via
  [eth-lre/book2dial](https://github.com/eth-lre/book2dial) (**CC-BY-SA 4.0**).
- Optional school-stage math problems and prerequisite graph come from
  [`allenai/mathfish`](https://huggingface.co/datasets/allenai/mathfish) and
  [`allenai/achieve-the-core`](https://huggingface.co/datasets/allenai/achieve-the-core)
  (**ODC-By 1.0**).
- Learner personas are sampled from
  [`nvidia/Nemotron-Personas-USA`](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA)
  (**CC-BY 4.0**), and math problems from
  [`dmacjam/eduardoRL-transfer-dataset`](https://huggingface.co/datasets/dmacjam/eduardoRL-transfer-dataset).
