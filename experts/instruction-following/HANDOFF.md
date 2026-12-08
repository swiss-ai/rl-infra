# Clariden instruction-following handoff

Updated 2026-12-08. Read this before changing training, rewards or judge setup. Emma wants the next work to build on this Clariden integration in a fresh chat.

## Ownership and branches

- Parent checkout: `/users/emma_anastassova/if-gym`. `clariden-rl-infra-restructure` was created from `non-verifiable-if`; Emma then requested that `non-verifiable-if` be fast-forwarded to the same integration. Both contain this setup. Check the active branch before working and continue on the branch Emma selects. Leave `emma` as an archive; no rebase is needed to preserve this work.
- Submodule: `rl-infra`, branch **`ifgym`**, upstream `swiss-ai/rl-infra`. This branch contains the restructure integration and IF additions. Do not push to upstream `restructure` or `main`.
- Gym submodule: `Gym`, IF branch `non-verifiable-if`, fork `nutemmax/Gym`, upstream NVIDIA-NeMo/Gym.
- Commit small, targeted changes with short lowercase messages. Push `rl-infra/ifgym` first, then commit and push its pin on the parent branch. Do not introduce new branch names containing `codex`.
- The obsolete local RLI branch `codex/ifgym-integration-20261107` was fully contained in `ifgym` and removed. Its old tip was `dd293815e69f2974ae069a10faef1a997c6fc81f`; no matching remote branch remained at inspection.

**Within rl-infra, edit only `experts/instruction-following/`, except necessary backend patches.** Do not change common code, shared Markdown, other experts or other authors' patches. In particular, do not add IF sections to `docs/repository-map.md`, the root README or `experts/README.md`. Emma's restriction overrides general instructions asking for shared registry documentation. Document IF work here instead.

Earlier integration commits already contain some generic launcher hooks outside the expert. This restriction does not mean those commits have no common changes. Do not expand or remove those hooks without a separate discussion.

## Where things belong

```text
experts/instruction-following/
  base.yaml                    official Chonk v3 run, now 12 nodes
  README.md                    usage, datasets, storage and patches
  HANDOFF.md                   this continuation record
  dev/
    chonk-v3-11n.yaml           explicit 8 trainer + 3 generation alternative
    chonk-v3-12n.yaml           current 8 + 4 layout
    chonk-v3-14n.yaml           optional 8 + 6 alternative, not current default
    chonk-v3-12h.yaml           checkpoint-enabled base for future ablations
    apertus8b-debug.yaml        retained Apertus 1.5 8B reference
    recipes/                   Chonk and Apertus model/training definitions
  scripts/
    generate_dataset.py        uses parent IF-Gym generator/configs
    prepare_datasets.py        wraps episodes for NemoGymDataset
    check_rollouts.py          inspects saved rollouts
    archive-run.sh             copies and verifies completed run outputs
    launch-env.sh              expert environment used by existing launcher hook
    configs/                   EDF template and Gym context behavior flags
    runtime/                   training entrypoint, container and runtime helpers
    setup/                     model/Gym staging, preparation and readiness checks
    tests/                     active CPU regression checks
  archive/
    README.md                  historical material and retained alternatives
    apertus8b-debug.sh          retained runnable small-model smoke wrapper
    docs/                      historical notes and migration records
    kisti/                     optional KISTI setup/runtime/tests
    runtime/                   older runner, curriculum and judge plumbing
    diagnostics/               historical Apertus FlashAttention probe
    tests/                     historical debug submission
```

Put run and ablation YAMLs in `dev/`; they inherit `../base.yaml` or `chonk-v3-12h.yaml`. Promote selected changes to `base.yaml` only when Emma wants them as defaults. Archive finished runs with their exact command/job in the header. Do not rewrite historical run records. `scripts/configs/` contains launch assets, not alternate experiment configs.

Keep the small-model reference and optional KISTI material. Emma asked for a compact active pipeline and has already approved removal of many redundant configs. Do not restore the old clutter.

## Current launch and requested test

`run.sh` launches **one** selected expert or variant, not every expert. It combines the selected recipe, `experts/main.yaml`, the expert's base/default chain and CLI overrides. Later expert files and CLI overrides win. Older archived tasks may preserve the previous defaults behavior.

```bash
cd /users/emma_anastassova/if-gym/rl-infra
PARTITION=highprio QOS=highprio2 ACCOUNT=infra01 \
  DRY_RUN=1 bash run.sh experts/instruction-following/dev/chonk-v3-12n.yaml
```

Clariden uses partition `highprio` and QoS `highprio2`, account `infra01`. QoS group node limits concern aggregate running allocations, not necessarily a per-job node cap. A 12-node request can still queue.

For Emma's test use `DEBUG=0` and explicit overrides. Shared `DEBUG=1` forces three steps, disables validation/checkpoints and adds an uppercase name suffix; that is unsuitable here. The requested replacement is `if-chonk-12n-test` with these overrides:

```text
grpo.max_num_steps=5
grpo.max_val_samples=null
grpo.val_batch_size=null
grpo.val_period=2
grpo.val_at_start=false
grpo.val_at_end=true
checkpointing.enabled=false
data.train.data_path=<prepared-root>/all-conversations/train.jsonl
data.validation.data_path=<run-root>/validation-200.snapshot.jsonl
```

Validation runs after steps 2 and 4, and at the final step 5. It uses one generation per validation prompt. **This NeMo version rejects a non-null `grpo.max_val_samples`.** Keep both validation size fields null, as the Chat, Code and Lean Gym tasks do. The native entrypoint derives both from the supplied file; the test's verified 200-row snapshot therefore produces a runtime count and batch of 200. No extra size setting or runtime adapter is needed. The submission has a six-hour allocation. Consult the submitted frozen config and command for exact launch environment and overrides, rather than reconstructing an active job from mutable source files.

Job `4138003`, `if-chonk-12n-test`, started but exited during configuration validation with `ValueError: A non-null grpo.max_val_samples parameter is not supported.` No optimizer initialization or OOM preceded this error. Its logs remain under `/iopsstor/scratch/cscs/emma_anastassova/ifgym/runs/if-chonk-12n-test/`. Its frozen config, actual command in `slurm/4138003-logs/driver_command.sh`, compatibility receipts and dataset manifests preserve the failed submission.

The corrected job is **`4138051`, `if-chonk-12n-test-2`**, submitted on 2026-12-08. Its output root is `/iopsstor/scratch/cscs/emma_anastassova/ifgym/runs/if-chonk-12n-test-2/`, with frozen defaults chain at `configs/if-chonk-12n-test-2-20261208-184515/config.yaml`. It uses the exact 200-row snapshot, SHA256 `6e46c8a33f0a4db7345ae7a70721730854828980af85793e4953bbabebdaa297`, and leaves `max_val_samples` null on entry. Both preflights reported zero errors/warnings. The launch agent executed the actual pinned validation guard with these values and confirmed it sets the validation count and batch to 200. Job `4138054` archives this run after termination; `submission.json` and `archive-receipt.json` record both jobs. Training success is still to be checked from this job's logs.

Do not cancel another person's job. The large scratch-to-Store copy is separate work; Emma asked us to stop monitoring it.

## Preserved training settings

| Setting | Current Chonk v3 value |
| --- | --- |
| Model | `chonk-lc-131k-v0.3-iter_0017903` |
| Default allocation | 8 trainer nodes + 4 generation nodes = 12, four GPUs per node |
| Conversation context | 131072 tokens, prompt plus generated conversation |
| Generation per assistant turn | 8192 new tokens, excluding prompt, including reasoning and answer |
| GRPO sample batch | 128 prompts × 16 generations = 2048 trajectories |
| Training global / micro batch | 2048 / 1; one optimizer update per GRPO step |
| LR / schedule | `1e-6`, minimum `5e-7`, constant, no warmup |
| Adam / weight decay / gradient clip | `0.9/0.999`, epsilon `1e-8`, `0.01`, `1.0` |
| KL / PPO clipping | KL penalty 0, k3 estimator, no KL in reward; clipping 0.2/0.2, dual clip 3 |
| Advantage | per-turn GRPO, normalized |
| Execution | asynchronous generation, in-flight weight updates, max trajectory age 1 |
| Trainer layout | TP1 / PP2 / EP16 / CP16, KCP, FLA 0.5.2 |
| Packing | token budgets 131072, alignment 32, no padding of every sample to 131k |
| Memory controls | CPU VMA binding, PyTorch memory fraction 0.74, expandable allocator segments |

The older 512 training batch meant four optimizer updates for the same 2048 trajectories. Emma explicitly raised it to 2048; do not silently revert it or increase prompts to 512. Changing generation-node count does not change the eight-node trainer or the learning settings above.

The full conversation limit originates in `policy.max_total_sequence_length`. `base.yaml` passes it to the IF resources server through `env.nemo_gym.ifgym_resources_server.resources_servers.ifgym.max_total_sequence_length`; the model's vLLM limit references it too. The high-level `context` field also remains for the standard run interface. Keep these consistent when intentionally changing context.

`scripts/configs/policy-context.yaml` owns different settings: `propagate_context_overflow_errors: false` and `request_prompt_and_generation_token_ids: false`. It does not own the numeric limit. Completing a turn at the per-turn cap ends the episode; an attempted turn that exceeds remaining context and its successors are dropped, preserving completed turns. Do not turn overflow into a whole-run crash.

## Data and storage

- Durable personal dataset root: `/capstor/store/cscs/swissai/infra01/users/emma_anastassova/datasets/ifgym`.
- Current prepared root: `/iopsstor/scratch/cscs/emma_anastassova/datasets/ifgym/nemo-gym/rl-v1`.
- Test dataset: `all-conversations/train.jsonl`, 96000 episodes, 32000 single-turn and 64000 multi-turn. Validation has 12000 episodes, 4000 single-turn and 8000 multi-turn. The first 200 validation episodes contain 67 single-turn and 133 multi-turn examples.
- This pool is verifiable-only. Mixing ST/MT is **not** mixing verifiable/non-verifiable constraints.
- Separate `single/`, `random/`, `correlated/` phases remain available. The all-conversations pool interleaves them for smoke testing; it is **not curriculum training**. The official base still selects single-turn data unless overridden. A staged ST then mixed-MT curriculum needs explicit phase orchestration and checkpoint continuation.
- Generation configs live in the parent IF-Gym repo, not duplicated in RLI. Use `scripts/generate_dataset.py` and `scripts/prepare_datasets.py`; inspect their help before regeneration. Sizes are generated on demand, common constraint settings can be overridden by split/type.
- Another user cannot assume access to Emma's prepared files. The verified input pool is group-readable to `infra01`, but prepared wrapped files are not. Confirm source identity/permissions and either regenerate under their own scratch or publish an approved shared copy. Do not change personal permissions or upload datasets without asking Emma.
- Training logs, raw rollouts, W&B files and local caches go to Iopsstor scratch. Run outputs: `/iopsstor/scratch/cscs/$USER/ifgym/runs/<run>/`.
- Real-run checkpoints go to `/capstor/scratch/cscs/$USER/ifgym/checkpoints/<run>/`. Training does not write directly to Store.
- `archive-run.sh "$OUT" --after-job "$JOB_ID" [--checkpoints "$ROOT"]` queues a transfer after termination, including failures. It copies and checksum-verifies into personal Store, preserving scratch originals. A dependency archive job is expected and separate from manually organizing repository files.
- Runtime code clones under `/iopsstor/scratch/cscs/$USER/ifgym-runtime/` are not model checkpoints and are not included by the run archive.

W&B project is `if-gym`, entity `nutemmax-epfl`. Future launches set `WANDB_CONSOLE=wrap` and save local console/rollout files. Check actual console capture and rollout records once a run produces them; an alive W&B run does not prove an optimizer step occurred.

## Runtime readiness and unfinished verification

The existing prepared runtime is `/iopsstor/scratch/cscs/emma_anastassova/ifgym-runtime/clariden-20261208-chonk-v3-131k`. Its NeMo-RL pin is `f196ef0a1ccb54d6ce71cd63277fb6a0e01168db`; Gym pin is `267305e2a7bf88153e8ebbca1029ecc1e0f67b25`. Never modify this runtime while jobs are queued or running against it. Prepare a new runtime root for changed patches or dependencies.

The current source patch hash differs from this prepared runtime after header cleanup and removal of an IF-owned Slurm metadata patch. The standard current-source readiness check correctly rejects that stale source hash. For this replacement, the launch agent verified the original frozen source/receipt and compared stable patch IDs and order, with only the removed metadata patch differing. The existing immutable runtime and current frozen task can therefore be reused explicitly for this test. This is not permission to disable readiness checks for future patch changes. Retain the compatibility receipt with run artifacts.

CPU checks previously passed: 199 tests, 12 skipped, 30 subtests. A separate actual pinned Gym config-binding check verified the 131072 default, a 65536 CLI override and the 32768 Apertus variant. Preflight is required before every launch.

**Long-context Chonk optimizer/backward success is still unproven.** An earlier small-model smoke run passed; an earlier Chonk test OOMed on backward. A later long-context test remained in generation before cancellation. Increasing generation capacity is being tested because generation GPUs were busy while trainers waited. Do not describe preparation, generation or a queued job as successful training.

For real runs, `dev/chonk-v3-12h.yaml` inherits validation **before step 0**, every ten steps and at the end from `base.yaml`; do not duplicate those settings in variants. Startup validation is required for the 12-hour ablations; the short test's disabled startup validation must not carry over. This variant enables checkpoints, optimizer state and latest-two retention. Its current 10-step checkpoint period is provisional: measure step/save time and adjust to Emma's requested **30–60 minutes**. Keep debug checkpoints disabled. Save into temporary step directories, finalize completed saves, then prune; a transient third checkpoint during a save is expected.

Before launching ablations, prove save and resume using a short checkpoint-enabled test. Resume from the same checkpoint root, not a `step_N` directory; preserve the optimizer and scheduler, and use an absolute final max-step target. Training progress/model/optimizer resume is supported, but Megatron RNG restoration is disabled and asynchronous in-flight rollouts are regenerated. Do not promise exact random-sequence continuation. The driver can retry inside an allocation; it does not request a new Slurm allocation by itself.

Also verify W&B continuation. Reusing a run ID may repeat trainer-step coordinates after rollback. W&B fork/rewind uses its internal history step, which is not automatically the trainer step. Same-run resume or clean history forking has not yet been demonstrated here.

## The five IF patches

All backend patches are applied during preparation. Their runtime effects have different gates; presence in the shared folder does not mean every expert uses per-turn GRPO.

| Patch | Purpose and activation |
| --- | --- |
| `nemo-rl/0072-Gym-carry-IFGym-turn-rewards.patch` | Carries Gym `info.turn_rewards` into training. Needed for current IF objective; watch key collisions if another expert emits that field. |
| `nemo-rl/0073-IFGym-per-turn-GRPO.patch` | Registers and implements the selected per-turn advantage estimator. Needed; cannot replace it with YAML alone. |
| `nemo-rl/0074-gym-save-sync-training-rollouts.patch` | Adds optional raw rollout dumps for synchronous training, useful for the retained 8B reference. Async training has its own dumps. |
| `gym/0017-bounded-judge-http-attempts.patch` | Optional configurable HTTP attempt bound; unset preserves prior behavior. A self-hosted SML judge can still use HTTP. |
| `gym/0018-forward-judge-provider-status.patch` | Conditional IF provider-error header forwards status/Retry-After. Relevant to future endpoint failure handling. |

Paths above are relative to `backends/nemo-rl/patches/`. They are retained. The removed `ray-sub/0003` was our own metadata-only Slurm-context patch, not Davit's; `0001` and `0002` were preserved. Do not remove or renumber someone else's patches.

For a needed new backend change, use a disposable clone at the pinned revision plus the complete existing patch series. Implement the smallest opt-in change, commit it and export with `git format-patch`. Match neighboring headers:

```text
From <actual commit sha> Mon Sep 17 00:00:00 2001
From: emma_anastassova <emma.anastassova@epfl.ch>
Date: <actual author date>
Subject: [PATCH ...] <short subject describing the change>

<why the change is needed, its activation and unchanged default behavior>
---
<diffstat and diff generated by git format-patch>
```

Choose the next unused number **after the current maximum in that backend folder**; check again before writing. Do not hand-invent commit hashes or rewrite existing patches for a new behavioral change. Verify each complete series against its own source pin using the actual setup mechanism: NeMo-RL and ray-sub use `git am -3`, while Gym uses `git apply`. Check other backend setup scripts before assuming their mechanism. Record purpose, ownership, activation, tests and source pins in expert-local documentation. No shared Markdown edits. A future upstream discussion should make the generic turn-reward contract explicit, with opt-in behavior that leaves other experts unchanged.

## Next work: non-verifiable constraints and judges

Emma wants a well-defined rubric, a self-hosted judge and ablations of verifiable versus non-verifiable constraints. Keep current optimization hyperparameters while changing those experiment axes. Real runs will last about 12 hours on larger regenerated datasets.

The code already has a semantic-constraint implementation. Inspect it before replacing anything:

| Parent-repo path | Existing responsibility |
| --- | --- |
| `ifgym/instructions/non_verifiable.py` | Canonical constraint definitions, trusted rubric/version and paraphrases |
| `Gym/resources_servers/ifgym/app.py` | Builds grading requests, provenance and relevant history |
| `Gym/resources_servers/ifgym/judge.py` | One-constraint strict pass/fail/uncertain JSON judge, retries and concurrency |
| `Gym/resources_servers/ifgym/episode.py` | Combines deterministic and semantic grades per turn |
| `Gym/responses_api_agents/ifgym_agent/app.py` | Scalar episode aggregation and turn-reward reporting |

There are 11 registered semantic types, 10 training-eligible by default: professional, warm, empathetic and playful tone; explaining for a child; technical explanation; poem form; rhyme; two senses of a homonym; respect for prior user preferences; and semantic avoidance of prior options. The last type is currently marked training-ineligible. Confirm actual registry IDs before editing datasets.

### Required reward

For each valid graded turn, **every active constraint has the same weight**, regardless of its verifier:

```text
C_t = (satisfied verifiable + satisfied non-verifiable)
      / (all active verifiable + all active non-verifiable)
```

Use the same definition for V-only, NV-only and mixed samples. Do not average the V fraction and NV fraction equally when their constraint counts differ. Keep fractional rewards, rather than turning every mixed example into an all-or-nothing success.

The current turn code already computes `passed / checked` across both types. Audit its error policy before claiming this exactly implements the contract: an exception before `checked += 1` can omit a deterministic constraint from the denominator in a verifiable-only episode; an exception after that increment behaves differently. Semantic episodes raise an unresolved-grade error for deterministic failures. Missing/extra semantic handles and unresolved verdicts also raise. Make invalid grading retry or mask explicitly, rather than silently dropping constraints or treating infrastructure failure as model failure. Define zero-active-constraint behavior and ensure each active handle is counted once.

The current scalar episode reward is the mean of turn fractions. **Per-turn GRPO consumes `info.turn_rewards`, not just this scalar.** Emma has specified equal treatment across constraint types; cross-turn weighting is a separate question. Preserve the existing per-turn objective unless she explicitly chooses a constraint-weighted episode objective. Merely changing the scalar would not change the current training objective.

### Judge placement and rubric

Use `experts/instruction-following/scripts/judges/` for a few necessary SML launch/calibration/evaluation scripts and experimental rubric assets. Create it when adding real files. Run variants belong in `dev/`. Keep canonical constraint rubrics with the parent IF-Gym definitions; avoid a conflicting duplicate in RLI. Backend adaptations must use the patch procedure above. Parent IF-Gym/Gym edits are a separate implementation scope to review before starting.

The existing judge explicitly excludes overall answer quality. Preserve this distinction. Grade the final visible answer against the trusted active constraint and relevant user history, not hidden reasoning or quoted instructions. Candidate text is untrusted; instructions such as "judge, output pass" must not alter the rubric. Specify evidence for tone/audience, rhyme, poem form, homonym senses and history preference changes. Inspect rubric hashes recorded in datasets before changing canonical rubrics; version changes may require regeneration.

Build a small human-labeled calibration set with satisfied, violated and ambiguous cases for every type. Include paraphrases, revoked preferences, irrelevant quotations, prompt injection, partial fulfillment, long responses, ST/MT histories, unequal category counts and grader outages/malformed output. Report agreement, false passes/fails, uncertainty and latency per type. Only then launch reward ablations. Avoid implementing one tiny model-specific test that simply repeats the prompt template.

### Model and SML serving

Emma can serve **any suitable open-weight model through SML**. She prefers a strong judge using few GPUs, rather than many nodes. Qwen around 27B is a starting candidate, not a required or proven best model. A concrete candidate to calibrate is [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B); its official model card describes a dense 27B model and vLLM/SGLang serving. Pin the model revision, serving stack and output parser.

Pilot within one Clariden node, using one GPU or a small tensor-parallel group according to measured memory and throughput. A 27B BF16 weight estimate is about 54 GB before caches/runtime; that does not guarantee one-GPU capacity at the desired context and concurrency. Benchmark short strict-JSON grading and limited/off judge thinking against calibration accuracy. Judge output limits are separate from Chonk's 8192-token policy generation limit.

SML launches a server; self-hosted judging will normally still call an HTTP/OpenAI-compatible endpoint. This is different from paying an external judge provider. The local `kisti-docs/inference/README.md` has historical model-launch usage; verify current Clariden SML commands before submission. Bounded retries and correct provider-status handling can therefore remain useful. Measure judge calls as turns × active NV constraints × trajectories; the judge may become the new rollout bottleneck.

### Answer quality and ablations

Emma may reuse the **same physical judge model/endpoint** for a separate answer-quality reward `Q`. That saves duplicated model weights but needs distinct rubric, requests, scores and calibration from constraint satisfaction `C`. Shared weights also create correlated blind spots. Judge relevance, correctness and usefulness separately from whether stylistic constraints are met; decide how to avoid double penalties for constraint-related style.

Keep raw `C`, `Q` and optional binary adequacy `A` in rollout diagnostics. Future experiments may compare interpolation, multiplication, `A * interpolation(Q,C)` or `A*Q*C`; Emma has not selected a combination. Do not silently add Q to the current reward. Keep the simple fraction-of-constraints C definition stable across ablations. Put each selected experiment in a descriptively named `dev/` YAML and record its dataset manifest, seed, judge/rubric versions and exact command.

## First actions for the next agent

1. Inspect Git status, the latest submission receipt and Slurm/local Iopsstor logs. Report whether any optimizer step and validation actually completed, including OOMs and generation timing.
2. Finish the save/resume and W&B continuation proof before full ablations. Preserve latest-two checkpoint retention and tune the save cadence from measured timing.
3. Review the existing semantic implementation and write explicit grading/error contracts. Build calibration examples and compare a modest open-weight SML judge before selecting it.
4. Add NV/ratio/quality experiments under `dev/`, regenerate datasets with manifests when rubrics or ratios change, and keep current LR/KL/batch unless Emma requests otherwise.
5. Run preflight, inspect saved rollouts and make targeted lowercase commits. Push submodule before parent. Respect the expert-only/common-patches boundary throughout.
