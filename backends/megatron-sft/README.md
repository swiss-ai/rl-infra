# Megatron SFT backend

Supervised fine-tuning of Apertus 2 models with the Apertus SFT trainer of Megatron-LM-MoE (`--ap-sft`, branch
`feat/sft_trainer_ap2`), the trainer of the chonk-sft runs. `run.sh` hands a task to this backend when its recipe
says `backend: megatron-sft`; the command is the usual one:

```bash
DRY_RUN=1 bash run.sh shared/sft/chonk-v04-131k.yaml   # settings and Megatron arguments, nothing submitted
DEBUG=1 bash run.sh experts/stem/sft/minichonk.yaml    # debug partition, 10 steps, no checkpoints
bash run.sh experts/stem/sft/minichonk.yaml            # full run (W&B)
RUN=<name> bash run.sh experts/stem/sft/minichonk.yaml # the same name again resumes from its checkpoint
```

The job (`job/train.sbatch`) tracks Raphael Kreft's Apertus 2 SFT launcher (`SwissAI-pretrain`,
`apertus-2/sft/sft-chonk.sh` on branch `ap2-sft`, `e520778`) with the model factored out into YAML recipes:
training, optimizer (MD/Muon), learning-rate schedules (`cosine`, `constant`, `WSD`, and others), SFT arguments (BFD
packing, per-token loss, loss mask `auto`), full multi-set validation, node-local JIT caches, multi-node libfabric
`strtok` shim, streamed checkpoint staging, resume, lineage recording, opt-in hang diagnostics, and auto-requeue.
`config/preflight.py` computes the exact iteration count without a training job, and `config/check.sh` validates a
task's setup and data before submission.

The folders by when they run, as in `backends/nemo-rl/`:

| Path | Runs | Contents |
|---|---|---|
| `launch.sh` | every launch, last | Maps recipe and task keys to the job's environment, freezes configs/manifests/validation sets, runs `setup.sh`, submits `job/train.sbatch` |
| `env/` | read by every script | `stack.env` (pinned Megatron-LM-MoE `12e9a39d6` with per-SHA checkout path, `Apertus_2_instruct` `b801ff1`, PyTorch 25.12 EDF, FLA 0.5.2 + KDA gate kernel, `SFT_OUT`), `edf.toml` (`pytorch2512-uccl-fdfd78fc`) |
| `setup/` | every launch, login node; `mix.sh` by hand | `setup.sh` (atomic blobless clones of trainer and tokenizer at pinned commits); `mix.sh` with `mix.py` (multi-part SFT ablation mix builder with `parts:` and `validation:`; for full production mixes use `swiss-ai/sft-data-apertus2` `scripts/mix/` with configs and v0.4-mirrored templates in [`shared/sft/mixes/README.md`](../../shared/sft/mixes/README.md), `data.depth: 2`, and `data.manifest`) |
| `lib/` | sourced / spawned by `train.sbatch` | `validation.lib.sh` (shared validation configuration and `DATA_ARGS` builder), `runtime.lib.sh` (libfabric `strtok` shim, node-local Triton/DeepGEMM cache seeding, run lineage, Slurm time parsing, unified run summary), `hang-catcher.sh` (opt-in UCCL/DeepEP hang sampler and backtrace collector) |
| `config/` | by hand | `preflight.py` (iteration total of a data folder without a job, for `AUTO_REQUEUE=1 TOTAL_ITERS=<N>`); `check.sh` and `check_mix.py` (pre-submission setup and data integrity check of a task) |
| `job/` | inside the job | `train.sbatch` (layout/manifest/checkpoint checks, Megatron arguments, lineage, FLA + `strtok` shim, local JIT caches, hang catcher, resume, auto-requeue, `EVAL_ONLY`) |

A run also reads two files outside this folder (plus mix/validation rule configs and summaries tracked under `shared/sft/mixes/`):

| File | What it holds |
|---|---|
| `recipes/sft/<model>.yaml` | base checkpoint, architecture flags (`model_args`), parallelism (including `parallel.pp_layout`), batch, sequence length, learning rates, KDA kernel switches (`kda_env`) |
| `shared/sft/<task>.yaml` or `experts/<expert>/sft/<task>.yaml` | `recipe:`, data (`data.root`, `data.glob`, `data.depth`, `data.manifest`, `data.loss_mask`, `data.num_workers`), validation (`validation.mode`, `validation.root`, `validation.sets`, `validation.eval_interval`, `validation.eval_iters`, `validation.pct`), `ema.*` (`ema.alpha`, `ema.start`, `ema.end`, `ema.stride`), `wandb_project`, `wandb_base_url`, `hang_catcher`; any recipe key it repeats wins |
| [`shared/sft/mixes/README.md`](../../shared/sft/mixes/README.md) | per-run mix/validation rule configs, v0.4 template rules (`template-v0.4-mix-rules.json`, `template-v0.4-val-rules.json`), and generated `MIX.md` / `SUMMARY.md` built with `swiss-ai/sft-data-apertus2` `scripts/mix/` (see the [Apertus Handbook](https://apertus-handbook.swissai.svc.cscs.ch/engineering/models/apertus-2/post-training/sft-runs/#after-the-lock-mixing-validation-and-training)) |

Manifest (`data.manifest`) and validation set (`validation.sets`) paths resolve as absolute paths, else relative to the
task file's directory, else relative to the repository root, and are frozen into `${SFT_OUT}/configs/<run>/datasets.txt`
and `validation.txt` at launch. `validation.sets` lists `<loss_name> <prefix>` per line (relative prefixes resolve under
`validation.root`). `WANDB_BASE_URL` is exported only when set in the environment or YAML.

Settings can be replaced for one launch from the environment: `BASE_CKPT_DIR`, `BASE_CKPT_ITER`, `NODES`, `JOB_TIME`,
`SEQ_LEN`, `MBS`, `GBS`, `TP`, `PP`, `EP`, `CP`, `CP_IMPL`, `PP_LAYOUT`, `EPOCHS`, `LR`, `MLR`, `GAINS_LR`, `MIN_LR`,
`ROUTER_LR`, `LR_WARMUP_FRACTION`, `LR_SCHEDULE`, `LR_WSD_DECAY_STYLE`, `LR_WSD_DECAY_ITERS`, `LR_WSD_DECAY_FRACTION`,
`OVERRIDE_OPT_PARAM_SCHEDULER`, `QB_EMA`, `SAVE_INTERVAL`, `MAX_DOCS_PER_BIN`, `SFT_DATA_ROOT`, `SFT_DATA_GLOB`,
`SFT_DATA_DEPTH`, `DATA_MANIFEST`, `LOSS_MASK`, `NUM_WORKERS`, `VALIDATION_MODE`, `VALID_ROOT`, `VALID_SETS`,
`VALID_DATA_PREFIXES`, `VALID_DATA_NAMES`, `VALID_DATA_WEIGHTS`, `EVAL_INTERVAL`, `EVAL_ITERS`, `VALID_PCT`,
`EMA_ALPHA`, `EMA_START`, `EMA_END`, `EMA_STRIDE`, `WANDB_BASE_URL`, `HANG_CATCHER`, and the job runtime dials
(`EXIT_ITERS`, `LR_DECAY_ITERS`, `NO_SAVE`, `DEBUG_SAVE`, `EVAL_ONLY`, `EMA_FP32`, `SEED`, `AUTO_REQUEUE`,
`TOTAL_ITERS`, `REQUEUE_TIME`, `CKPT_STAGING`, `STRTOK_SHIM`, `JITCACHE_LOCAL`, `DG_CACHE_LOCAL`, `TRITON_TAR`,
`DG_CACHE_STORE`). `SFT_EXTRA_ARGS` (space-separated Megatron flags, appended last) carries site- or launch-specific
flags.

A new model is a recipe: its architecture flags come from the base checkpoint's saved arguments (`common.pt`, or
`modelopt_run_config.yaml` next to it), not from newer pretraining launch configs. The recipe's `model_args` come
last in the Megatron arguments and can replace a launcher default (`recipes/sft/chonk.yaml`: `--recompute-modules`).
The saved arguments also fix the experts' layout: the Chonk and MegaChonk pretraining checkpoints store the routed
experts for expert offloading (`--moe-use-offloading-experts` with in-place FP8 weights, keys
`mlp.experts.experts.weight1/weight2`), and a recipe that loads them needs those flags; without them the load stops
at a missing `linear_fc1` key. A base folder without `latest_checkpointed_iteration.txt` (the MegaChonk pretraining
folder) loads at the recipe's `base_iteration` through a link folder under `SFT_OUT/base-links/`.

Runs write under `SFT_OUT` (`$SCRATCH/megatron-sft`):
- `configs/<run>/`: frozen `task.yaml`, `recipe.yaml`, `model_args.txt`, optional `datasets.txt` and `validation.txt`,
  and `lineage.tsv` (appended on every saved run with `rl_infra_sha`, `megatron_sha`, `container_env`, and `image`,
  warning on `megatron_sha`/`image` drift across resumes and setting `WANDB_NOTES` if unset).
- `logs/`, `ckpts/<run>/`, `runs/` (TensorBoard, W&B), and `cache/` (dataset indices, Python packages, `strtok` shim,
  shared fallback JIT caches).

By default (`JITCACHE_LOCAL=1`, `DG_CACHE_LOCAL=1`), Triton, TorchInductor, and DeepGEMM caches live in node-local
`$TMPDIR` (cleaned up on job exit). To seed them from pre-warmed read-only stores without per-job harvesting, set
`TRITON_TAR=<path.tar>` and/or `DG_CACHE_STORE=<dir>`: local rank 0 seeds each node and ranks 1..3 wait.

A shallow copy of a recipe for a quick check on few nodes: `BASE_CKPT_DIR=none` (random weights) with
`SFT_EXTRA_ARGS` replacing the depth flags (`--num-layers`, `--linear-attention-freq`, `--moe-layer-freq`) and `TP`,
`PP`, `EP`, `CP`, `PP_LAYOUT` set for the smaller node count. It tests the flags and the layout, not the checkpoint.
Without `BASE_CKPT_DIR=none`, and with `--linear-attention-freq` set to the checkpoint's pattern for those first
layers, it loads them from the base checkpoint and tests the checkpoint's keys as well.

## Sites

`DEBUG=1` uses the site's debug settings: `DEBUG_PARTITION`, `DEBUG_MAX_NODES` and `DEBUG_JOB_TIME` (default: `debug`,
4 nodes, 22 minutes, as on Clariden), sets `NO_SAVE=1`, and defaults `EXIT_ITERS=10` (preserving explicit `EXIT_ITERS`
and `EVAL_INTERVAL` overrides for smoke tests). A recipe larger than the debug partition is checked with them set, for
example Chonk v0.4 (96 nodes) on Clariden:
`DEBUG=1 DEBUG_PARTITION=highprio DEBUG_MAX_NODES=96 DEBUG_JOB_TIME=01:30:00 EVAL_INTERVAL=10 EXIT_ITERS=20 SBATCH_EXTRA=--qos=highprio2 bash run.sh shared/sft/chonk-v04-131k.yaml`.

## Schedules, checks, mixes, EMA, and KDA export

Additional task keys and utilities supported by this backend:

- **LR schedules (`lr.*`):** `lr.schedule` supports `cosine` (default), `constant`, `linear`, `inverse-square-root`, and
  `WSD`. For `WSD`, set `lr.wsd_decay_style` (`cosine` [default], `linear`, `exponential`, or `minus_sqrt`) plus either
  `lr.wsd_decay_iters` or `lr.wsd_decay_fraction` (auto-resolved from `TOTAL_ITERS` or `config/preflight.py`). Set
  `lr.override_scheduler: true` when branching a WSD cooldown from a constant-LR checkpoint with optimizer state.
- **Mix validation and run modes:** `validation.root: mix` auto-discovers `<part>.bin` under
  `${SFT_DATA_ROOT}/validation` at job start for named per-part validation (`validation.interval` aliases
  `validation.eval_interval`). `EVAL_ONLY=1` scores validation sets once and exits without saving; `DEBUG_SAVE=1` keeps
  checkpoints during `DEBUG=1`.
- **Pre-submission checks (`config/check.sh`):** Run `bash backends/megatron-sft/config/check.sh <task>` on the login
  node to verify the recipe, base checkpoint, data glob/manifest, mix report, validation config, LR schedule, EMA
  settings, and `DRY_RUN` Megatron arguments; add `DEEP=1` to also run `config/check_mix.py` in a one-node job.
- **Multi-part ablation mixes (`setup/mix.sh`):** `bash backends/megatron-sft/setup/mix.sh <spec.yaml>` builds
  `parts:` + `validation:` SFT ablation mixes (e.g. [`shared/sft/mixes/lc5b-sft-20b-v04.yaml`](../../shared/sft/mixes/lc5b-sft-20b-v04.yaml))
  with per-part token budgets, `mix.json`, and `validation/<part>.{bin,idx}` for `validation.root: mix`.
- **Offline checkpoint EMA (`ema.*`, [`shared/sft-checkpoint/ema.sh`](../../shared/sft-checkpoint/ema.sh)):** Setting
  `ema.alpha` (with optional `ema.start`, `ema.end`, `ema.stride`) queues `shared/sft-checkpoint/ema.sh` with `afterok`
  when checkpoints are saved and `AUTO_REQUEUE=0` (or run `CKPT=<dir> EMA_ALPHA=<a> bash shared/sft-checkpoint/ema.sh`
  manually after a chained run).
- **KDA HF export ([`shared/sft-checkpoint/export_kda.sh`](../../shared/sft-checkpoint/export_kda.sh)):** Converts a KDA
  Megatron checkpoint (MiniChonk or KDA 5B LC, raw iterate or EMA) to the Hugging Face `sft_export` layout via
  `hfconverter`: `SRC=<ckpt_root_or_iter> OUT=<out_dir> [AFTER=<job_id>] bash shared/sft-checkpoint/export_kda.sh`.

## 5B SFT ablation setup (KDA 5B LC)

Ready-to-run 20B presets on `recipes/sft/lc5b.yaml` (`GBS=48`, 32 nodes, `~3.4h`, `router_lr` unset = `matrix_lr`, `QB EMA 0.9`, `max_docs_per_bin: 1024`). Multipliers below are relative to the prior `1.0x` MiniChonk/KDA 5B baseline (`lr = 6.8412e-5`, `matrix_lr = 3.40989e-4`, ratio `4.984x`):

- **Default balanced preset (`shared/sft/lc5b-sft-20b-wsd.yaml`, defaults in `recipes/sft/lc5b.yaml`):** `2.4x` LR (`1.6419e-4 / 8.1837e-4`) + WSD 20% cosine cooldown (`min_lr = 1.6419e-5`, `0.1x` of `lr`/`gains` under `--min-lr-mode absolute`). Grounded in a 12-run `GBS x LR x schedule` + offline EMA ablation on `20.0B` stratified `v0.4` tokens (`shared/sft/mixes/lc5b-sft-20b-v04.yaml`; full report tracked in [Cold-start SFT #1035](https://github.com/swiss-ai/apertus-program/issues/1035)): `1.0x` constant LR was under-trained (`33%` MATH-500), while `2.4x` WSD 20% achieved the lowest 11-domain val loss (`0.7636`, beating both offline EMA and `2.4x`/`3.6x` peak Cosine), best coding scores, and strong `base_sft` retention (`57.2%`).
- **Max post-train signal preset (`shared/sft/lc5b-sft-20b-maxsignal.yaml`):** `4.8x` constant LR (`3.2838e-4 / 1.6367e-3`) + offline EMA `alpha = 0.5` on 10%-spaced checkpoints (`47.0%` MATH-500, `57.3%` IFEval, `41.5%` BFCL v3, `54.0%` `base_sft`). For minority-domain fidelity (e.g., MedQA), override `nodes: 16`, `gbs: 32`, `job_time: "08:00:00"`, `lr.{lr,gains,min}: 2.7365e-4`, `lr.matrix: 1.3640e-3`, `save_interval: 478`, `validation.eval_interval: 478`, `ema.end: 4780` (`38.3%` PT-Avg, `43.0%` MedQA, `~6.2h`).

### Scaling settings across data budgets `D` (`GBS=48`, 32 nodes)

Only `D = 20B` was swept directly; larger/smaller budgets below are a scaling prior (`LR(D) ~ LR(20B) / sqrt(D / 20B)`, capped at the verified `4.8x` stability ceiling at `10B`, anchored by `#1461` 35B/58B runs and `LR ∝ sqrt(GBS)` invariance). Run a quick 2-point LR sanity check if committing to large `60B+` sweeps. For `GBS=32` (16 nodes), multiply LRs by `sqrt(32/48) = 0.816`.

| Data budget `D` | Steps (`GBS=48`) | Wall-clock (32n) | Balanced LR (`lr / matrix_lr`) | Max-signal LR (`lr / matrix_lr`) | Schedule |
|---:|---:|---:|---|---|---|
| `10B` | `~1,595` | `~1.7h` | `1.64e-4 / 8.18e-4` to `2.05e-4 / 1.02e-3` (`2.4x-3.0x`) | `3.28e-4 / 1.64e-3` (`4.8x`, capped) | `WSD` (`wsd_decay_fraction: 0.2`) or `constant` + EMA |
| **`20B` (verified)** | `~3,190` | `~3.4h` | **`1.64e-4 / 8.18e-4`** (`2.4x`) | **`3.28e-4 / 1.64e-3`** (`4.8x`) | **`WSD` (`wsd_decay_fraction: 0.2`)** or `constant` + `ema 0.5` (10 ckpts) |
| `40B` | `~6,380` | `~6.8h` | `1.16e-4 / 5.79e-4` (`1.7x`) | `2.32e-4 / 1.16e-3` (`3.4x`) | `WSD` (`wsd_decay_fraction: 0.2`) or `constant` + EMA |
| `60B` | `~9,570` | `~10.2h` | `9.48e-5 / 4.72e-4` (`1.4x`) | `1.90e-4 / 9.45e-4` (`2.8x`) | `WSD` (`wsd_decay_fraction: 0.2`) or `constant` + EMA |
| `116B` (`v0.4` full) | `~18,548` | `~19.8h` | `6.84e-5 / 3.41e-4` to `8.21e-5 / 4.09e-4` (`1.0x-1.2x`) | `1.37e-4 / 6.82e-4` (`2.0x`) | `WSD` (`wsd_decay_fraction: 0.2`) or `cosine` (`1.5x` balanced LR) |

- **Offline EMA window rule (when using `schedule: constant`):** Match `ema.alpha` to checkpoint stride `S` via `alpha = 1 - exp(-S / tau)`. For steep cold-start SFT, use a short window `tau ~ 0.13-0.15 * total_steps` (`alpha = 0.5` at 10% save cadence, or `alpha ~ 0.20` at `S = 100` for `20B` / `3,190` steps in the final 30%). For flatter continual loops, widen toward `#1395`'s `tau ~ 950` steps (`alpha = 0.1` at `S = 100`, or `1 - 0.9^(S/100)` at coarser strides).
- **Recommended 5B evaluation suite (`evals-svc`, `131,072` context, `T=0.6`, `high` effort, `parallel=2`):** `MATH-500` (`mean@4 / maj@4`), `IFEval` (`mean@4`), `MedQA` (`pass@1`), `BFCL v3`, `mbpp_instruct` (`pass@1,4`), plus 6 `base_sft` retention tasks. Exclude floor-collapsed `AIME 24/25`, `GPQA`, and noisy `humaneval_instruct`; treat `live_code_bench` v6 (`4-7%` at `high` `T=0.6`) as optional.
