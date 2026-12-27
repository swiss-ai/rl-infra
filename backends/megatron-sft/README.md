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
training, optimizer (MD/Muon), learning-rate schedule (3% warm-up, cosine), SFT arguments (BFD packing, per-token
loss, loss mask `auto`), full multi-set validation, node-local JIT caches, multi-node libfabric `strtok` TLS shim,
streamed checkpoint staging, resume, lineage recording, opt-in hang diagnostics, and auto-requeue. `config/preflight.py`
computes the exact iteration count without a training job.

The folders by when they run, as in `backends/nemo-rl/`:

| Path | Runs | Contents |
|---|---|---|
| `launch.sh` | every launch, last | Maps recipe and task keys to the job's environment, freezes configs/manifests/validation sets, runs `setup.sh`, submits `job/train.sbatch` |
| `env/` | read by every script | `stack.env` (pinned Megatron-LM-MoE `12e9a39d6` with per-SHA checkout path, `Apertus_2_instruct` `b801ff1`, PyTorch 25.12 EDF, FLA 0.5.2 + KDA gate kernel, `SFT_OUT`), `edf.toml` (`pytorch2512-uccl-fdfd78fc`) |
| `setup/` | every launch, login node; builders by hand | `setup.sh` (atomic blobless clones of trainer and tokenizer at pinned commits); `mix.sh` with `mix.py` (SFT and NTP `parts` mix builder; physical copy mode by default, `ZERO_COPY=1` / `subset_mode: index` for zero-copy `.idx` views); `documents.sh`/`documents.py` and `traces.sh`/`traces.py` (document and RL-trace builders for NTP mixes). See [`shared/sft/mixes/README.md`](../../shared/sft/mixes/README.md) for both `mix.sh` modes and the standalone `swiss-ai/sft-data-apertus2` `scripts/mix/` tools |
| `lib/` | sourced / spawned by `train.sbatch` | `validation.lib.sh` (shared validation configuration, `DATA_ARGS` builder, and `dataset_loss_groups` resolver), `runtime.lib.sh` (libfabric `strtok` shim, node-local Triton/DeepGEMM cache seeding, run lineage, Slurm time parsing, unified run summary), `hang-catcher.sh` (opt-in UCCL/DeepEP hang sampler and backtrace collector) |
| `config/` | by hand | `preflight.py` (iteration total of a data folder without a job, for `AUTO_REQUEUE=1 TOTAL_ITERS=<N>`); `check.sh` and `check_mix.py` (setup and data integrity check of a task) |
| `job/` | inside the job | `train.sbatch` (layout/manifest/checkpoint checks, Megatron arguments, lineage, FLA + `strtok` shim, local JIT caches, hang catcher, resume, auto-requeue, `EVAL_ONLY`, `ON_COMPLETE`) |

A run also reads two files outside this folder (plus mix/validation rule configs and summaries tracked under `shared/sft/mixes/`):

| File | What it holds |
|---|---|
| `recipes/sft/<model>.yaml` | base checkpoint, architecture flags (`model_args`), parallelism (including `parallel.pp_layout`), batch, sequence length, learning rates, KDA kernel switches (`kda_env`) |
| `shared/sft/<task>.yaml` or `experts/<expert>/sft/<task>.yaml` | `recipe:`, data (`data.root`, `data.glob`, `data.depth`, `data.manifest`, `data.loss_mask`, `data.num_workers`), validation (`validation.mode`, `validation.root`, `validation.sets`, `validation.eval_interval`, `validation.eval_iters`, `validation.pct`), `wandb_project`, `wandb_base_url`, `hang_catcher`; any recipe key it repeats wins |
| [`shared/sft/mixes/README.md`](../../shared/sft/mixes/README.md) | per-run mix/validation rule configs, v0.4 template rules (`template-v0.4-mix-rules.json`, `template-v0.4-val-rules.json`), and generated `MIX.md` / `SUMMARY.md` built with `swiss-ai/sft-data-apertus2` `scripts/mix/` (see the [Apertus Handbook](https://apertus-handbook.swissai.svc.cscs.ch/engineering/models/apertus-2/post-training/sft-runs/#after-the-lock-mixing-validation-and-training)) |

Manifest (`data.manifest`) and validation set (`validation.sets`) paths resolve as absolute paths, else relative to the
task file's directory, else relative to the repository root, and are frozen into `${SFT_OUT}/configs/<run>/datasets.txt`
and `validation.txt` at launch. `validation.sets` lists `<loss_name> <prefix>` per line (relative prefixes resolve under
`validation.root`). `WANDB_BASE_URL` is exported only when set in the environment or YAML.

Settings can be replaced for one launch from the environment: `BASE_CKPT_DIR`, `BASE_CKPT_ITER`, `NODES`, `JOB_TIME`,
`SEQ_LEN`, `MBS`, `GBS`, `TP`, `PP`, `EP`, `CP`, `CP_IMPL`, `PP_LAYOUT`, `EPOCHS`, `LR`, `MLR`, `GAINS_LR`, `MIN_LR`,
`ROUTER_LR`, `LR_WARMUP_FRACTION`, `LR_SCHEDULE`, `QB_EMA`, `SAVE_INTERVAL`, `MAX_DOCS_PER_BIN`, `SFT_DATA_ROOT`, `SFT_DATA_GLOB`,
`SFT_DATA_DEPTH`, `DATA_MANIFEST`, `LOSS_MASK`, `NUM_WORKERS`, `DATASET_LOSS_GROUPS`, `VALIDATION_MODE`, `VALID_ROOT`, `VALID_DATA_ROOT`, `VALID_SETS`,
`VALID_DATA_PREFIXES`, `VALID_DATA_NAMES`, `VALID_DATA_WEIGHTS`, `EVAL_INTERVAL`, `EVAL_ITERS`, `VALID_PCT`,
`EMA_ALPHA`, `EMA_START`, `EMA_END`, `EMA_STRIDE`, `EMA_FP32`, `WANDB_BASE_URL`, `HANG_CATCHER`, and the job runtime dials (`EXIT_ITERS`, `LR_DECAY_ITERS`, `NO_SAVE`, `DEBUG_SAVE`, `EVAL_ONLY`, `SEED`,
`AUTO_REQUEUE`, `TOTAL_ITERS`, `REQUEUE_TIME`, `ON_COMPLETE`, `CKPT_STAGING`, `STRTOK_SHIM`, `JITCACHE_LOCAL`, `DG_CACHE_LOCAL`,
`TRITON_TAR`, `DG_CACHE_STORE`). `SFT_EXTRA_ARGS` (space-separated Megatron flags, appended last) carries site- or
launch-specific flags.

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

## Continued training: interleaved RL and NTP rounds

The NTP phase of interleaved rounds ([docs/interleaved-ntp.md](../../docs/interleaved-ntp.md)) runs on this backend
with a `parts` mix (on-policy traces, pretraining documents, off-policy SFT) and four extra task keys:

- `validation.root: mix` (auto-discovers `<name>.bin` under `${SFT_DATA_ROOT}/validation` at job start for full named validation; `validation.interval` aliases `validation.eval_interval`).
- `lr.schedule` (`cosine`, `constant`, `linear`, or `inverse-square-root`).
- `ema.alpha`, `ema.start`, `ema.end`, `ema.stride` (queues `shared/sft-checkpoint/ema.sh` with `afterok` when checkpoints are saved and `AUTO_REQUEUE=0`).
- `dataset_loss_groups` (list or space-separated `NAME=SPEC` entries resolved against sorted `DATA_PATH_LIST` and passed to `--log-dataset-loss-groups`; supports numeric indices/ranges, `glob:<pattern>`, `all`, and `rest`, requiring `Megatron-LM-MoE#166`).

`EVAL_ONLY=1` scores validation sets once and exits without saving; `DEBUG_SAVE=1` keeps checkpoints during `DEBUG=1`;
`ON_COMPLETE=<cmd>` runs once in a clean environment when `TOTAL_ITERS` is reached. Before submitting:
`bash backends/megatron-sft/config/check.sh <task>` (`DEEP=1` also checks the data in a job).
