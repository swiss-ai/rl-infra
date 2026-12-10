# Lean 4 Formal Theorem Proving Expert (v3) — Run Specification

**Branch:** `lean-chonk-v3` (`swiss-ai/rl-infra`, branched cleanly off `restructure@3a4c5f1`)  
**Task Config:** [`experts/lean/base.yaml`](base.yaml) | [`experts/lean/dev/lean-v3-chonk-sftv03.yaml`](dev/lean-v3-chonk-sftv03.yaml)  
**W&B Project:** `apertus/apertus2-lean-expert`

---

## 1. Model & System Prompt

| Setting | Value |
|---|---|
| **Base Checkpoint** | Apertus 2 Chonk SFT v0.3 (`chonk-lc-131k-v0.3-iter_0017903`) |
| **Recipe** | [`recipes/chonk-sftv03.yaml`](../../recipes/chonk-sftv03.yaml) (`recipes/sizes/chonk-sftv03.yaml`) |
| **Architecture** | 108.27B total / 8.43B active MoE (256 routed experts, top-8), 31 KDA + 11 GQA layers, 131K context |
| **MoE Router** | `freeze_moe_router: true`, `moe_router_bias_update_rate: 0.0` |
| **Chat Frame / Thinking** | `shared/frames/apertus2-system-high.json` (`thinking: high`, `output_format: apertus2`) |
| **Output budget (train and validation)** | A `4,096`-token prompt leaves `65,536` tokens for thinking and the final proof. Shorter prompts can use the remaining space in the `69,632`-token context. |
| **Context and packing** | `max_input_seq_length: 4,096`, `max_total_sequence_length: 69,632`, `max_new_tokens: 69,632`, packing `69,632`, `CP=16` with KCP |
| **Sampling (Train & Val)** | `temperature: 1.0`, `top_p: 1.0`, `top_k: null`, `stop_token_ids: [12]` |
| **Step-0 Baseline (`minif2f` x2, `v4.34`)** | `42.28%` overall (`46.93%` valid / `37.60%` test); re-baselined on `v4.36.0` at step 0 |

---

## 2. Lean 4 Verifier Stack & Datasets

### Verifier Stack (Native Async `LeanKiminaEnvironment`, no NeMo-Gym)
- **Toolchain & Libraries:** Lean `v4.36.0` + Mathlib `v4.36.0` + `repl` `v4.36.0` (`1b9fdf8`) + Kimina Lean Server `b3c6c3ec`
- **Deployment:** Multi-node in-job Kimina pool (`4` servers × `24` warm REPLs = `96` REPLs on 16n `cheap`, auto-capped to `3 × 24 = 72` on 12n `lite`), pinned to `off_head`-excluded non-head vLLM nodes via `KIMINA_EXCLUDE_TRAIN_NODES` (Patch `ray-sub/0003`) so CPU-offloaded Megatron trainers never share host RAM with Kimina; `numactl --interleave=0-3`, `/dev/shm` staging (`8.85 GiB`/server), `bubblewrap` confinement, `KIMINA_MAX_REPL_USES=100`, `compilation_timeout=120s`, `max_retries=3`, least-inflight load balancing with automatic failover across healthy endpoints
- **Async Awaiting (Patch `0072`):** Native `calculate_rewards_async` awaits all concurrent Ray/Kimina futures directly on the asyncio event loop (eliminates the 32-thread `asyncio.to_thread` bottleneck)

### Training Dataset (`train_mixed.v436.jsonl` — `36,888` rows)
Built from `formalmathatepfl/rl_data` (`question` field only; `40,932` raw rows):
1. `-11` unparseable rows
2. `-54` narrow `>= 4`-decimal `OMR_problem_*` floating-point artifacts
3. `-3,872` rows failing Lean `v4.36.0` header/statement elaboration (`36,995` verified)
4. **`-107` miniF2F-contaminated rows** removed via two-stage decontamination (`scripts/decontam/`):
   - **Stage 1:** Multi-signal candidate retrieval (8-gram overlap + TF-IDF top-$k$ + canonical formal statement + rare-number overlap) → `1,447` candidate pairs (`1,268` unique training rows)
   - **Stage 2:** LLM semantic equivalence judge (`deepseek-v4-pro`) + parallel deterministic Lean `v4.36.0` `BEq+` cross-check (`100%` agreement on genuine formal duplicates) → **`41` exact duplicates + `66` near-variants dropped**, protecting `35` unique miniF2F `test` and `37` unique `valid` problems
- **Header homogeneity:** `100.0%` (`36,888 / 36,888`) share a single Kimina prewarm header (`import Mathlib\nimport Aesop`)
- **Exact duplicate prompts retained for Stage 1:** `1,150` prompt groups (`1,177` extra rows) occur more than once, all from `Goedel-LM/RL_dataset_V2`; theorem name, formal statement, and header are identical within each group. They are intentionally retained to preserve the verified dataset and its sampling distribution; M12 reports these genuine revisits rather than treating them as an `idx` bug.

### Validation Dataset (`minif2f-corrected-x2.v436.jsonl` — `972` rows)
- `244` `valid` × 2 + `242` `test` × 2 = **`972` rows** (`100.0%` single Kimina header; includes the 2 `test` problems requiring `set_option maxRecDepth` under Lean `v4.36.0` for exact denominator parity)
- Evaluated at steps `0, 15, 30, 45, 60, 75` (`val_period: 15`, `val_batch_size: 972`, `val_at_start: true`, `val_at_end: true`)

---

## 3. RL Algorithm, Optimization & Schedule

| Setting | Value | Rationale |
|---|---|---|
| **Algorithm** | Disaggregated Async GRPO (`max_rollout_turns: 1`) | Single-turn proof generation; `max_trajectory_age_steps: 2`, `in_flight_weight_updates: true` |
| **Batch Size** | **`512` prompts × `8` rollouts = `4,096` rollouts/step** | `train_global_batch_size: 4096` → exactly **1 on-policy optimizer step** per GRPO step (`force_on_policy_ratio: true`) |
| **Stage 1 Horizon** | **`75` steps** (resumable into a `200`-step cosine schedule) | `lr_decay_iters: 200`, `lr_warmup_iters: 8`, `lr_warmup_init: 1.0e-6` (Step 1 is a gentle nonzero update) |
| **Optimizer & LR** | AdamW (`cpu_offload: 1.0`), `lr: 1.0e-5`, `min_lr: 1.0e-6` | `adam_eps: 1e-14`, `adam_beta1: 0.9`, `adam_beta2: 0.999`, `weight_decay: 0.01`, `clip_grad: 1.0` |
| **Loss & Clipping** | Token-level PG loss, `KL = 0`, DAPO asymmetric clip `0.2 / 0.28`, dual-clip `3.0` | `seq_logprob_error_threshold: 1.5`, `positive_example_nll_weight: 0.0` |
| **IS Correction** | `tis` (`[0, 2.0]`) default — **Gate #3 compares `tis` vs. `icepop` (`[0.5, 2.0]`)** | Token-level (`sequence_level_importance_ratios: false`) |
| **Advantage Estimator (Patch `0073`)** | **Rollout-level Batch-Std GRPO** (`normalize_rewards: "batch"`, `use_leave_one_out_baseline: false`) | $A_i = (r_i - \mu_g)/(\sigma_{\text{batch}} + \epsilon)$ with $\sigma_{\text{batch}}$ computed over all `valid_mask` rollouts *before* `skip_zero_advantage_groups: true`; preserves exact reward-gap hierarchy across groups |
| **0/8 Circuit Breaker (Patch `0073`)** | **Dormant L1 token-gradient-share cap** `zero_verified_circuit_breaker_cap: 0.20` | Dormant (`scale = 1.0`) whenever `0/8`-verified groups contribute $\le 20\%$ of token-weighted $|A|$; rescales *only* `0/8` groups if exceeded, leaving mixed groups bit-identical |
| **Checkpointing** | `save_period: 15`, `save_before_validation: true`, `ft_save_period: 1`, `load_replay_buffer: false` | Safe resume without stale off-policy replay buffer |

---

## 4. Reward Function, Selective Overlong Masking & Penalties (Patches `0074`–`0075`)

Base reward is **`+1.0`** for a Lean `v4.36.0`-verified sorry-free proof and **`0.0`** otherwise. Global blind `overlong_filtering` and `reward_shaping` are disabled in favor of **Global DAPO Selective Overlong Loss-Masking** inside `LeanKiminaEnvironment`:

- **Honest non-looping length cut-off** (no doom-loop, no gibberish, no escape hatch): **`valid_mask = 0`**, `reward = 0.0` (excluded from group mean $\mu_g$, $\sigma_{\text{batch}}$, and PG loss).
- **Kimina infrastructure errors** receive `valid_mask = 0` and `reward = 0.0`. Transport and header timeouts are retried up to the configured attempt limit. A timeout reported by Kimina while executing the submitted proof is graded as an unsuccessful proof on the first attempt.
- **Pathological length cut-off** (looping, gibberish, or escape hatch): **unmasked** (`valid_mask = 1`) and penalized directly.

| Penalty | Weight | Scope | Trigger |
|---|---:|---|---|
| **Construction** | `-0.10` | Unverified only | Missing/unclosed final `lean4` block, `sorry`/`admit` in final block, non-whitelisted `set_option` (`maxHeartbeats` and `maxRecDepth` are whitelisted), or forbidden constructs in the final Lean block. For a cutoff without a Lean reply block, fenced Lean drafts are checked. |
| **No-termination** | `-0.15` | Verified & Unverified | Unclosed final fence, trailing text `> 32` chars after final fence, `no_reply` slip, or unmasked length cut-off |
| **Gibberish** | `-0.50` | Verified & Unverified | `>= 30` non-math non-Latin script characters (e.g. CJK repetition; Greek/Lean math Unicode excluded) |
| **Doom-loop (unverified)** | `-0.25` | Unverified (incl. length cut-off) | Any of 5 backtested detectors: `tail_exact`, `tail_near`, `escaped_verbatim`, `lean_deep_indent` (`>= 60` spaces), `lean_have_spam` (`>= 300` `have`) |
| **Doom-loop (verified)** | `-0.10` | Verified only | `escaped_verbatim` (`>= 5` copies spanning `>= 4,000` chars) only; `lean_have_spam` is exempt on verified proofs |

---

## 5. Hardware, Topology & Clariden Slurm Plan

- **Cluster:** CSCS Alps (Clariden), `4× GH200` per node, Slingshot, EDF container (`nemo-rl-apertus2` + Patches `0072`–`0075`)
- **Trainer Parallelism:** `8` nodes (`32` GPUs) — Megatron `TP=1, PP=2, EP=16, CP=16`, `flex` dispatcher (`deepep: true`), activation checkpointing on, `NRL_CUDA_MEMORY_FRACTION=0.74`
- **Inference Parallelism:** vLLM `TP=1, EP=4`, FP8 weights (`self_attn` kept BF16, `use_deep_gemm: false`), `async_engine: true`, `gpu_memory_utilization: 0.88`, chunked prefill + prefix caching enabled
- **Submission Queue:** `-A infra01 -p highprio --qos=highprio2` (`MaxTime: 3-00:00:00`, shared `GrpTRES=node=152` cap, single-job execution for all 75 steps)

| Tier | Layout | Earlier wall-time estimate at 32K context (75 steps) | Notes |
|---|---|---:|---|
| **`lite`** (Phase 4 Gate) | `12` nodes = `8` train + `4` vLLM | `~45–55 h` | Tight against `3-00:00:00` limit; used for Phase 4 Gate timing baseline |
| **`cheap`** (Stage 1 candidate) | `16` nodes = `8` train + `8` vLLM | `~24–32 h` | 2× vLLM throughput; fits cleanly in `1-12:00:00`–`2-00:00:00` and saves GPU node-hours if generation-bound (`T_gen_lite > 1.33 × T_train`) |

---

## 6. Pre-Launch Verification Gates (Phase 4) & Launch Commands

Before launching the 75-step Stage 1 run, [`experts/lean/dev/gates/gate_debug.yaml`](dev/gates/gate_debug.yaml) runs **`512 × 8` × `3` steps** (`lr_warmup_iters: 0` so step 1 updates at full `1.0e-5`, `val_at_start: true`, `GATE_AUDIT=1`) to verify:
1. **Gate #1 (Data & Baseline Parity):** `minif2f-corrected-x2.v436.jsonl` step-0 pass@1 vs. `v4.34` (`42.28%`), and `512`-prompt `train_mixed.v436` reward / penalty / masking distributions.
2. **Gate #2 (Numerics & vLLM FP8):** Verify FP8 weights, BF16 `self_attn`, `lm_head` dtype, and zero NaN/Inf.
3. **Gate #3 (Async KDA Staleness & IS Correction):** Run [`scripts/gates/analyze_gate3.py`](scripts/gates/analyze_gate3.py) on `${logger.log_dir}/gate3_diag` to stratify `gen_kl_error`, `is_oob_05_20`, and `p99` IS ratios by length (`<8K`, `8K–16K`, `16K–32K`, `32K–64K`, `64K+`) and decide `tis` vs. `icepop` and `lite` (`12n`) vs. `cheap` (`16n`).
4. **Gate #4 (Scheduler & Advantage Invariants):** Confirm `lr_decay_iters=200` does not clamp to `max_num_steps`, Batch-Std GRPO zero-sum + circuit breaker metrics log cleanly, and Kimina 64-REPL latency stays bounded.

```bash
# Phase 4 — Gate #1-#4 Verification Run (12n lite, 512x8 x 3 steps, 4h)
DEBUG=1 PARTITION=highprio SBATCH_EXTRA="--qos=highprio2" JOB_TIME=04:00:00 GATE_AUDIT=1 \
  bash experts/lean/scripts/kimina/run_native_v436.sh \
  experts/lean/dev/gates/gate_debug.yaml grpo.val_at_start=true

# Analyze Gate #3 diagnostics + lite-vs.-cheap node-tier efficiency
python3 experts/lean/scripts/gates/analyze_gate3.py <log_dir>/gate3_diag \
  --t-gen <T_gen_s> --t-train <T_train_s> --t-refit <T_refit_s> --t-val <T_val_s>

# Phase 5 — Full Stage 1 Run (75 steps, single job on highprio / highprio2; SIZE=cheap for 16n)
SIZE=cheap PARTITION=highprio SBATCH_EXTRA="--qos=highprio2" JOB_TIME=2-00:00:00 \
  bash experts/lean/scripts/kimina/run_native_v436.sh experts/lean/base.yaml
```
