# Repository map

Every file of the repository and its role (364 files, branch `restructure`, 2026-11-20). Roles:
**run** = used by every training run, **setup** = prepares sources, images, models or data,
**check** = a test or probe before or after a run, **tool** = analysis of a finished run,
**history** = kept as the record of past runs, not used by new ones.

## How a run passes through the files

```
bash run.sh stem      (experts/main.yaml + experts/stem/base.yaml)
 └ run.sh ─ sites/load.sh (site.env, sites/alps.env, env/stack.env)
   ├ config/config.sh            merges the task's defaults chain, copies every config file for the job
   ├ the recipe's nodes: + the size tier             node counts (tiers in run.sh)
   ├ the recipe's context_parallel (KCP above CP 4)  CP, packing, memory fraction
   ├ setup/setup.sh              NeMo-RL clone at the pin + patches, Megatron, Bridge, vLLM files, image
   ├ setup/stage_model.sh        model export staged on scratch
   ├ setup/setup-gym.sh          Gym checkout (tasks with `script:`)
   └ launch.sh
       ├ config/preflight.sh     config check (settings, dataset files), report next to the Slurm log
       ├ config/container.sh     container flags from env/edf.toml.template
       └ sbatch <clone>/ray.sub → job/numa_watch.sh (job/hang_watch.sh) on every node
           └ job/driver_retry.sh → job/driver.sh (job/pydeps.sh) → python examples/run_grpo.py
(paths under backends/nemo-rl/ unless they start at the top)
```

## Top level

| File | Role | Purpose |
|---|---|---|
| `run.sh` | run | The entry point: task file in, Slurm job out (rl-infra keys, tiers, context, config copies, setup, launch) |
| `README.md` | doc | Quick start, task files and tiers, NeMo-RL development, cluster notes |
| `AGENTS.md` | doc | Guidelines for agents and people: where to work, what needs the maintainers, patches, runs, commits |
| `site.env.example` | doc | Template of the personal, gitignored `site.env` (account, scratch, W&B) |
| `.gitignore` | — | Keeps `site.env` and generated files out of git |
| `docs/nemo-rl-architecture.md` | doc | How NeMo-RL works inside (driver, workers, refit) |
| `docs/repository-map.md` | doc | This file |
| `docs/interleaved-ntp.md` | doc | Interleaved RL and NTP rounds (RL traces + pretraining documents + SFT replay): the stages, data formats, options (loss weights, ratios, cosine or constant LR with EMA), checks and debug runs |
| `docs/MIGRATION.md` | doc | What changed with the restructure and how to move a branch from the old layout |
| `docs/runs.md` | history | Every run with its command, job and result |
| `docs/megachonk.md` | history | The MegaChonk runs: checkpoint, layouts, results |
| `docs/long-context.md` | history | GRPO at 32K-128K: patches, measurements, what limits a step |

## `sites/` (cluster profiles)

| File | Role | Purpose |
|---|---|---|
| `README.md` | doc | The profiles, the load order, how to add a cluster |
| `sites/load.sh` | run | Loads the settings in order: environment, `site.env`, site profile, stack env files |
| `sites/hangang.env` | run | KISTI HANGANG: account, partition, Slurm flags, scratch, pyxis, NCCL/libfabric fixes, mounts, image, Slingshot suffix, `RL_DATA_DIR` |
| `sites/alps.env` | run | CSCS Alps: the same for Clariden (container engine EDF) |

## `experts/` (what to train on, one folder per RL expert)

Every expert folder has `base.yaml` (its official run), `dev/` (variants), `archive/` (task files of runs that
happened, as they ran) and `scripts/` (data builders and checks); empty folders hold a `.gitkeep`.

| File | Role | Purpose |
|---|---|---|
| `main.yaml` | run | The run every expert shares: tier, time limit and context (resources), checkpoints, rollout dump, validation period; run.sh puts it under an expert's files |
| `README.md` | doc | The layout and the experts with their status |
| `stem/base.yaml` | run | STEM official run: 8 training sets, 3 validation sets, all environments, thinking level per dataset (`frames`), 135 steps (resources from main.yaml) |
| `stem/dev/gsm8k.yaml`, `stem/dev/dapo-math.yaml` | run | GSM8K and DAPO-Math on the pretraining checkpoint (the quick start) |
| `stem/dev/gsm8k-sft.yaml`, `dapo-math-sft.yaml`, `dapo-gsm8k-sft.yaml` | run | The same on an SFT checkpoint; DAPO + GSM8K 70/30 mix |
| `stem/dev/kl-check.yaml` | check | GRPO with a KL penalty against the reference policy (reference weights on the GPU) on DAPO-Math, Chonk SFT v0.2, tier lite, 32K |
| `stem/dev/minichonk-traces.yaml` | run | STEM on MiniChonk as the RL phase of an interleaved RL/NTP round: 100 steps, the per-step rollout dump with token ids (`env.train_dump_text_only: false`); `SFT_EXPORT` picks the round's model |
| `stem/dev/chem-rdkit-sft.yaml`, `stem/dev/reasoning-gym-sft.yaml` | run | Single-environment tasks: chemistry alone, Reasoning Gym alone (older layout) |
| `stem/archive/run5-32k-job1299180.yaml` | history | Run 5 at 32K (job 1299180) in the expert layout; its merged config equals the run's |
| `stem/archive/stem-mix-run1.yaml` … `run5.yaml`, `-run3-base`, `-run3-sciworld`, `-enigmata`, `-openqa-judge` | history | Task files of the STEM runs 1-5 and their trials, as they ran |
| `stem/frames/apertus2-system-sciworld-act.json`, `-high.json` | run | ScienceWorld's system frames: thinking medium or high, with the `act` tool declared (STEM only) |
| `stem/scripts/prepare_chem_rdkit.py`, `gen_chem_rdkit.py`, `gen_chem_rdkit.sbatch`, `prepare_reasoning_gym.py` | setup | Chemistry and Reasoning Gym rows |
| `stem/scripts/enigmata/` (15) | setup / check / history | Enigmata puzzle pool and dataset build, pass-rate scoring (its one-node recipe and tasks), environment test, the launcher of the Enigmata trial |
| `stem/scripts/scienceworld/` (18) | setup / check / history | ScienceWorld install, data build, episode probes and scoring, environment test, the launchers of its trial and debug run |
| `stem/scripts/eval/` | tool | Validation of an HF export with vLLM only (the run's own `grpo.validate()`), benchmark sets (AIME, MATH-500, MMLU-Pro, held-out training sets) |
| `stem/README.md` | doc | The STEM expert's files |
| `stem/sft/minichonk.yaml`, `chonk.yaml`, `megachonk.yaml`, `apertus15-8b.yaml` | run | STEM SFT tasks, one per SFT recipe: a rendered Apertus 2 data folder (`data.root`) or a JSONL file (`sft_data`, Apertus 1.5 8B) |
| `code/base.yaml`, `chat/base.yaml`, `tool-use/base.yaml`, `lean/base.yaml` | template | Take the latest archived run through `defaults` until written |
| `code/scripts/sandbox/*` (9) | setup / run | Code sandbox node for code_gen: server, harness, data, start script, attack test |
| `lean/scripts/*` (11) | setup / run | Lean 4 sandbox (NeMo-Skills image) and its data |
| `code/archive/code-gen-sft.yaml`, `code-gen-osb-sft.yaml` | history | Competitive coding on Gym's code_gen, tests on a sandbox node or on OpenSandbox pods |
| `code/dev/minichonk-code-traces.yaml` | run | Gym's code_gen on MiniChonk (sandbox node, async GRPO, 1 + 1 nodes) as the code RL phase of an interleaved RL/NTP round, with the per-step rollout dump |
| `code/archive/harbor-osb-sft.yaml`, `harbor-verified-sft.yaml` | history | Harbor terminal/SWE tasks with Terminus-2 on OpenSandbox |
| `code/README.md` | doc | How to run the Harbor SWE/terminal tasks (prerequisites, credentials, commands) |
| `code/scripts/` (5 files) | setup / check | Harbor task sets; micro-tasks and their nop/oracle check on real pods |
| `code/scripts/long-context/launch-code-ctx.sh`, `recipes/` (4) | run / history | Coding on code_gen at 32K-128K (sandbox node or pods, CP, KCP, driver node) and its node layouts |
| `code/scripts/trainer-memory.sh` | check | Trainer memory tests on the 16K coding task |
| `chat/archive/ultrafeedback-rubric.yaml`, `-sft.yaml`, `-sft-2judges.yaml`, `-sft-3judges.yaml` | history | General chat rewarded by one, two or three LLM judges on rubrics, AlpacaEval validation |
| `chat/scripts/prepare_ultrafeedback.py`, `prepare_alpaca_eval.py`, `ultrafeedback-few-shot.txt` | setup | Rows and few-shot prompt of the rubric tasks |
| `chat/scripts/check_rubric_judge.sh`, `.py` | check | The rubric judge model on one GPU, scored with Gym's rubric_judge prompts, before a run |
| `tool-use/archive/workplace-assistant-sft.yaml` | history | Tool calls on Gym's workplace assistant (27 simulated tools) |
| `tool-use/dev/minichonk-workplace-traces.yaml` | run | The workplace assistant on MiniChonk (async GRPO, 1 + 1 nodes) as the tool-use RL phase of an interleaved RL/NTP round, with the per-step rollout dump |
| `lean/archive/lean-sft.yaml` | history | Lean 4 proving with Gym math_formal_lean |
| `medical/`, `safety/`, `knowledge/`, `translation/` `base.yaml` | template | Placeholders: medical multiple choice; safety, knowledge and translation graded by the shared judge |

## `shared/` (pieces the task files take in; not experts)

| File | Role | Purpose |
|---|---|---|
| `README.md` | doc | What each folder holds |
| `frames/apertus2-system.json`, `-high.json` | run | System frame of the Apertus 2 format: thinking medium, high |
| `chat-templates/apertus15-thinking.jinja` | run | Apertus 1.5 SFT training format (linearised thinking; one user turn and its answer), the chat template of `recipes/sft/apertus15-8b.yaml` |

| `judges/llm-judge.yaml` | run | The LLM judge grader (`env.llm_judge`: verdict, scoring, frames), taken in by STEM and the judge-based templates |
| `judges/judge_stats.py` | tool | Judge load summary after a run (from a server's `stats_path` file) |
| `judges/servers/gemma-4-26B-A4B-it.yaml` | run | The judge server with gemma-4-26B-A4B-it (`env.extra_judge_pools.gemma-4-26B-A4B-it`, server `judge_gemma-4-26B-A4B-it`: one replica per GPU; the expert sets its `num_nodes`) |
| `prompts/gsm8k-five-shot.txt`, `stem-mix-four-shot.txt` | run / history | Few-shot prompts read at run time (GSM8K on the pretraining checkpoint; STEM runs 1-2) |
| `scripts/stage_judge_model.sh` | setup | Downloads a judge model to scratch |
| `scripts/strip_few_shot.py` | setup | Removes the few-shot prompt from prepared Gym rows (for SFT checkpoints) |
| `scripts/convert_rl_ckpt.sh` | tool | NeMo-RL checkpoint to an HF export |
| `scripts/analysis/` (5) | tool | Rollout index and statistics, per-step timings and rewards, vLLM load, rank start stagger |
| `scripts/network/` (3) | check | Network interfaces and Ray transfer speed between two nodes |
| `scripts/sandbox/` (4) | check | OpenSandbox pod health and capacity |
| `scripts/ntp/round.sh` | run | One interleaved RL/NTP round as a chain of jobs: RL per expert, traces, mix, NTP (EMA), export |
| `sft-checkpoint/` (8) | check | Serving and chatting with SFT checkpoints, AIME check, SFT data audit, conversion; README: the Apertus 2 message format |
| `sft-checkpoint/ema.sh`, `ema.sbatch` | setup | EMA of a run's checkpoints (Megatron-LM-MoE merge.py, PR #49: fp32, bias-corrected, alpha 0.1), the decay of a constant-LR run |
| `sft-checkpoint/export_kda.sh`, `export_kda.sbatch` | setup | Megatron checkpoint of a KDA model (MiniChonk) to the HF export the RL recipes take (`sft_export`), with hfconverter c28ed66 |
| `debug/score-text.yaml` | check | Teacher-forced log-probabilities of plain text (not a training task) |
| `sft/minichonk-v02mix.yaml`, `minichonk-v02mix-v03hp.yaml` | run | General SFT of MiniChonk on the chonk-v0.2-minichonk mix; `-v03hp`: the chonk-sft-v0.3 hyperparameters, 4,440 steps (the MiniChonk SFT checkpoint of the RL recipes) |
| `sft/megachonk-v1-16k.yaml` | run | The MegaChonk SFT v1 run: one epoch of the chonk-sft-v0.3 mix at 16K (capstor copy), 1,890 steps on 64 nodes |
| `sft/mixes/chonk-v0.2-minichonk.yaml` | setup | Data-mix specification of MiniChonk's mix, built by `backends/megatron-sft/setup/mix.sh` |
| `sft/minichonk-ntp-r0.yaml`, `minichonk-ntp-debug.yaml` | run | NTP phase of round 0 on MiniChonk (from SFT iteration 4,440; named validation per part; cosine, or constant LR with EMA); its debug run |
| `sft/mixes/minichonk-ntp-r0.yaml`, `minichonk-ntp-debug.yaml` | setup | NTP mixes (parts layout): on-policy traces, pretraining documents (MegaChonk tranche_01), off-policy SFT replay, 1 : 1 : 1; the small debug mix |
| `sft/kda5b-s30.yaml` | run | SFT of the KDA 5B offline-KD base on S30 at 131,072 tokens (16 nodes, CP 8): constant LR without warm-up, a checkpoint every 100 steps and an EMA of them afterwards; per-dataset validation with loss, perplexity and predictive entropy |
| `sft/mixes/kda5b-s30.yaml` | setup | S30: a random 30 % of the chonk-sft-v0.4 training mix from every dataset (34.9B tokens, full length), one part per dataset (parts layout) |
| `sft/lc5b-i.yaml` | run | Arm I of the cold-start study: one NTP phase from the KDA 5B LC base on lc5b-d20s5 (20B documents and 5B SFT tokens mixed), constant LR, EMA of the checkpoints |
| `sft/lc5b-b1.yaml` | run | Arm B, stage 1: continued pretraining of the KDA 5B LC base on the document part of lc5b-d20s5 |
| `sft/lc5b-b2.yaml` | run | Arm B, stage 2: SFT from the last iterate of lc5b-b1 on the SFT parts of lc5b-d20s5, EMA of the checkpoints |
| `sft/mixes/lc5b-d20s5.yaml` | setup | 80/20 NTP mix: 20B tokens of MegaChonk tranche_01 documents (PII documents dropped) and 5B SFT tokens (14.3 % of S30 per dataset), one part per dataset |
| `sft/lc5b2-i.yaml` | run | Scaled-up arm Mixed: one NTP phase from the KDA 5B LC base on lc5b-d58s58 (58.2B documents and 58.2B SFT tokens mixed), 32 nodes, chained jobs |
| `sft/lc5b2-b1.yaml` | run | Scaled-up arm PT->SFT, stage 1: continued pretraining on the document part of lc5b-d58s58 |
| `sft/lc5b2-b2.yaml` | run | Scaled-up arm PT->SFT, stage 2: SFT from the last iterate of lc5b2-b1 on the SFT parts of lc5b-d58s58 |
| `sft/mixes/lc5b-d58s58.yaml` | setup | 50/50 NTP mix: 58.2B tokens of MegaChonk tranche_01 documents and 50 % of the chonk-sft-v0.4 training mix (58.2B tokens) per dataset |
| `sft/lc5b-e001-t01-sft100.yaml`, `-t02-sft20.yaml`, `-t03-sft10.yaml`, `-t04-sft5.yaml` | run | E001 SFT-share sweep on KDA 5B LC (optimized T08 setup: 32 nodes, GBS 48, constant LR 1.64e-4 / 8.18e-4, router=MLR, `--log-dataset-loss-groups`): Gate 1 100% SFT (5.0B) and Stage 1 20% / 10% / 5% SFT (2.8B SFT + 11.2B / 25.2B / 53.2B PT) |
| `sft/mixes/lc5b-e001-t01-sft5b.yaml`, `-t02-sft20.yaml`, `-t03-sft10.yaml`, `-t04-sft5.yaml` | setup | E001 NTP mixes (parts layout, v0.4 SFT proportions + tranche01-58b-131k-nopii PT documents) |

## `recipes/` (how to train: model and algorithm)

| File | Role | Purpose |
|---|---|---|
| `chonk-sftv02.yaml` | run | The active recipe, one file on NeMo-RL's defaults: Chonk SFT v0.2; Megatron trainer (TP1 PP2 EP16, Adam lr 2e-6 constant, optimizer on CPU); vLLM FP8 (EP4 per node); async GRPO (512 x 16, one optimizer step, staleness 4, TIS 2.0) |
| `megachonk.yaml` | template | MegaChonk pretraining checkpoint: TP4 PP8 EP16, vLLM TP4 EP32 replicas of 8 nodes, 4,096 tokens per GPU; no expert yet |
| `sft/minichonk.yaml`, `sft/chonk.yaml`, `sft/megachonk.yaml` | run | SFT recipes for the Apertus SFT trainer (`backend: megatron-sft`): base checkpoint and iteration, layout, learning rates, model flags; MiniChonk 41,093 (4 nodes, 16K), Chonk 3,576 (16 nodes, 8K), MegaChonk 96,000 (64 nodes, 16K, its own trainer commit) |
| `sft/kda5b.yaml` | run | SFT recipe of the KDA 5B offline-KD base (iteration 157,209; MiniChonk architecture, vocabulary divisible by 256, quantile balancing histogram) at 131,072 tokens with CP 8 |
| `sft/lc5b.yaml` | run | SFT/NTP recipe of the KDA 5B LC base (131,072 tokens, iteration 4,768): the kda5b architecture, no cap on messages per packed sequence, optimized T08 setup (32 nodes, GBS 48, constant LR 1.64e-4 / 8.18e-4, router=MLR) |
| `sft/apertus15-8b.yaml` | run | Apertus 1.5 8B base through NeMo-RL SFT (`backend: nemo-rl-sft`) |
| `README.md` | doc | What a recipe is, the active ones, how to add a variant |
| `archive/*.yaml` (34) | history | Recipes of earlier runs as they were (pretraining checkpoint, SFT v0.1 / 19374 / v0.2, MegaChonk, AdamW or Muon, judge-node layouts); archived task files and launchers use them |
| `archive/chain/*.yaml` (27) | history | The experiment chain they build on (GSM8K -> DAPO -> FP8 -> Apertus 2 format), formerly `experiments/grpo-chonk/`; `README.md` there: the GSM8K -> DAPO comparison (vLLM against Megatron inference, AdamW against Muon) |

## `backends/megatron-sft/` (the Apertus SFT trainer)

Used when a task's recipe says `backend: megatron-sft`: run.sh hands the task to `launch.sh`.

| File | Role | Purpose |
|---|---|---|
| `README.md` | doc | How the backend runs, recipe and task keys, data, sites, debug runs |
| `launch.sh` | run | Task and recipe keys to environment variables (layout, learning rates, data, base checkpoint, trainer commit), debug settings, `sbatch job/train.sbatch` |
| `job/train.sbatch` | run | The job: Apertus 2 SFT/NTP launcher (MD/Muon, schedule, SFT packing and loss mask, `dataset_loss_groups`, resume, auto-requeue, `EVAL_ONLY`, `ON_COMPLETE`) and layout/base-checkpoint checks |
| `lib/validation.lib.sh`, `lib/runtime.lib.sh`, `lib/hang-catcher.sh` | run | Validation and `dataset_loss_groups` helpers, multi-node libfabric `strtok` shim, node-local JIT cache seeding, run lineage, and opt-in hang catcher |
| `setup/setup.sh` | run | Blobless clones of the trainer (Megatron-LM-MoE at the backend's or the recipe's commit) and the tokenizer |
| `config/preflight.py` | check | Iteration total of a data folder without a job (`TOTAL_ITERS` for auto-requeue) |
| `env/stack.env`, `env/edf.toml` | run | The stack: commits, clone paths, image, outputs; the container |
| `setup/mix.sh`, `setup/mix.py` | setup | Builds an SFT data mix from a specification (`shared/sft/mixes/`) in a one-node job; NTP mixes (`parts`): token ratio and loss weight per part, named validation sets |
| `setup/documents.sh`, `setup/documents.py` | setup | Pretraining documents (Megatron shards) as Apertus 2 document messages with loss on the payload, for NTP mixes |
| `setup/traces.sh`, `setup/traces.py` | setup | An RL run's rollouts (NeMo-RL per-step dump) as SFT data with the run's token ids and weights on the generated tokens, for NTP mixes |
| `config/check.sh` | check | Setup check of a task: recipe, base checkpoint, data, mix report, validation and trainer commit, LR schedule, EMA, then the DRY_RUN; `DEEP=1`: check_mix.py in a job |
| `config/check_mix.py` | check | A mix folder as the trainer reads it: index and sizes, weights, sequence lengths, Apertus 2 framing of documents and conversations |

## `backends/nemo-rl/` (launching NeMo-RL)

| File | Role | Purpose |
|---|---|---|
| `README.md`, `patches/README.md` | doc | The folders by when they run; how patches are applied and added |
| `launch.sh` | run | Config + node count → preflight, container flags, `sbatch ray.sub` with the driver command |
| `sft/launch.sh` | run | NeMo-RL SFT (`examples/run_sft.py`) for HF checkpoints: the launcher of `backend: nemo-rl-sft` recipes |
| `env/stack.env` | run | The stack: clone paths, image, overlay, driver, outputs (`OUT`) |
| `env/pin` | run | NeMo-RL fork commit + PRs, Automodel, Megatron-LM-MoE, Bridge, vLLM files, Gym, apertus-common commits |
| `env/edf.toml.template` | run | Container image, mounts and environment |
| `setup/setup.sh` | run | Builds or updates the clone (PRs, patches by subject), Megatron, Bridge, vLLM files, image |
| `setup/stage_model.sh` | run | Stages the model export on scratch (copied small files, linked shards; modeling code check), every launch |
| `setup/setup-gym.sh` | run | NeMo Gym checkout for Gym tasks (`script:`) |
| `config/config.sh` | run | Merges a defaults chain as NeMo-RL does; freezes config copies for a job |
| `config/container.sh` | run | Renders the container spec into EDF (Alps) or pyxis flags |
| `config/preflight.sh` | run | Prints the settings that matter and fails on known mistakes and missing dataset files, before submission |
| `job/driver.sh` | run | Driver entry in the container: overlay, W&B key, unbuffered Python |
| `job/pydeps.sh` | run | Python overlay the image lacks (nemo-lens, soundfile; Gym, Reasoning Gym, apertus-common, KCP's flash-linear-attention when needed) |
| `job/driver_retry.sh` | run | Restarts a failed driver in the same allocation from the latest checkpoint |
| `job/failure_report.sh` | run | Summary file of a failed driver attempt |
| `job/numa_watch.sh`, `job/hang_watch.sh` | run | Per node: host memory on GPU HBM, Ray log copies; stack dumps when the job looks stuck, stops a hung driver |
| `diagnostics/check_env.sh`, `check_env_job.sh` | check | Stack sanity check on one GPU node; `check_env_job.sh` runs it, the others here or a repository script as a one-node job |
| `setup/download_model.sh` | setup | Downloads an HF repository from a compute node |
| `patches/ray-sub/` (2) | run | NeMo-RL's `ray.sub` for the Alps container engine / pyxis, applied first |
| `patches/nemo-rl/0001-0067` (59) | run | Our NeMo-RL changes on top of the pin, applied in order |
| `patches/megatron/` (7) | run | Megatron-LM-MoE: optimizer and checkpoint fixes, 0007 = KCP context parallelism for the KDA layers |
| `patches/gym/` (15), `automodel/` (2), `vllm/` (1) | run / setup | Changes to Gym, Automodel, the vLLM Apertus 2 model |

## Still out of place (next cleanup steps)

- `experts/code/scripts/long-context/launch-code-ctx.sh` duplicates `run.sh` for coding (sandbox job, KCP, node
  layouts); the code expert needs its `experts/code/base.yaml` written (now a template) and tiers like STEM.
- `experts/stem/scripts/enigmata/launch.sh`, `scienceworld/launch.sh`, `debug16.sh`, `probe.sh`,
  `experts/code/scripts/trainer-memory.sh`: launchers with their own overrides (they now run from this repository).
