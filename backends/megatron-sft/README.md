# Megatron SFT backend

Supervised fine-tuning of Apertus 2 models with the Apertus SFT trainer of Megatron-LM-MoE (`--ap-sft`, branch
`feat/sft_trainer_ap2`), the trainer of the chonk-sft runs. `run.sh` hands a task to this backend when its recipe
says `backend: megatron-sft`; the command is the usual one:

```bash
DRY_RUN=1 bash run.sh experts/stem/sft/minichonk.yaml   # settings and Megatron arguments, nothing submitted
DEBUG=1 bash run.sh experts/stem/sft/minichonk.yaml     # debug partition, 10 steps, no checkpoints
bash run.sh experts/stem/sft/minichonk.yaml             # full run (W&B)
RUN=<name> bash run.sh experts/stem/sft/minichonk.yaml  # the same name again resumes from its checkpoint
```

The job (`job/train.sbatch`) is Raphael Kreft's Apertus 2 SFT launcher (swiss-ai/pretrain,
`apertus-2/sft/sft-kda-*.sh` on branch `ap2-sft`, 042eb97) with the model taken out: training, optimizer (MD/Muon),
learning-rate schedule (3 % warm-up, cosine), SFT arguments (BFD packing, per-token loss, loss mask `auto`), resume and
auto-requeue are his. `config/preflight.py` is his `sft-preflight.py`.

The folders by when they run, as in `backends/nemo-rl/`:

| Path | Runs | Contents |
|---|---|---|
| `launch.sh` | every launch, last | Recipe and task keys to the job's environment (layout, learning rates, data, base checkpoint, trainer commit), debug settings, `sbatch job/train.sbatch` |
| `env/` | read by every script | `stack.env` (trainer and tokenizer commits: Megatron-LM-MoE 8983149, `Apertus_2_instruct` b801ff1; the PyTorch 25.12 EDF, FLA 0.5.2 and its KDA gate kernel; `SFT_OUT`), `edf.toml` (the container) |
| `setup/` | every launch, login node; the rest by hand | `setup.sh` (blobless clones of the trainer and the tokenizer at those commits); `mix.sh` with `mix.py` (an SFT data mix from a specification in `shared/sft/mixes/`, built in a one-node job); `documents.sh`/`documents.py` and `traces.sh`/`traces.py` (the document and trace datasets of NTP mixes) |
| `config/` | by hand | `preflight.py` (iteration total of a data folder without a job, for `AUTO_REQUEUE=1 TOTAL_ITERS=<N>`); `check.sh` and `check_mix.py` (setup check of a task and its data) |
| `job/` | inside the job | `train.sbatch` (the SFT job: checks of layout and base checkpoint, Megatron arguments, resume, auto-requeue) |

A run also reads two files outside this folder:

| File | What it holds |
|---|---|
| `recipes/sft/<model>.yaml` | base checkpoint, the architecture flags (`model_args`, the checkpoint's own), parallelism, batch, sequence length, learning rates, KDA kernel switches (`kda_env`) |
| `experts/<expert>/sft/<task>.yaml` | `recipe:`, the data folder (`data.root`, `data.glob`, `data.loss_mask`), `wandb_project`; any recipe key it repeats wins |

Settings can be replaced for one launch from the environment: `BASE_CKPT_DIR`, `BASE_CKPT_ITER`, `NODES`, `JOB_TIME`,
`SEQ_LEN`, `MBS`, `GBS`, `TP`, `PP`, `EP`, `CP`, `EPOCHS`, `LR`, `MLR`, `GAINS_LR`, `MIN_LR`, `ROUTER_LR`,
`LR_WARMUP_FRACTION`, `QB_EMA`, `SAVE_INTERVAL`, `SFT_DATA_ROOT`, `SFT_DATA_GLOB`, `LOSS_MASK`, and the launcher's
own dials (`VALID_PCT`, `EXIT_ITERS`, `LR_DECAY_ITERS`, `NO_SAVE`, `SEED`, `AUTO_REQUEUE`, `TOTAL_ITERS`).
`SFT_EXTRA_ARGS` (space-separated Megatron flags, appended last) carries settings of a site or of one launch, such
as a different `--attention-backend`.

A new model is a recipe: its architecture flags come from the base checkpoint's saved arguments (`common.pt`, or
`modelopt_run_config.yaml` next to it), not from newer pretraining launch configs. The recipe's `model_args` come
last in the Megatron arguments and can replace a launcher default (`recipes/sft/chonk.yaml`: `--recompute-modules`).
The saved arguments also fix the experts' layout: the Chonk and MegaChonk pretraining checkpoints store the routed
experts for expert offloading (`--moe-use-offloading-experts` with in-place FP8 weights, keys
`mlp.experts.experts.weight1/weight2`), and a recipe that loads them needs those flags; without them the load stops
at a missing `linear_fc1` key. A base folder without `latest_checkpointed_iteration.txt` (the MegaChonk pretraining
folder) loads at the recipe's `base_iteration` through a link folder under `SFT_OUT/base-links/`.
Runs write under `SFT_OUT`
(`$SCRATCH/megatron-sft`): `configs/<run>/` (frozen task, recipe and flags), `logs/`, `ckpts/<run>/`, `runs/`
(TensorBoard, W&B) and `cache/` (dataset indices, Python packages, Triton caches).

A shallow copy of a recipe for a quick check on few nodes: `BASE_CKPT_DIR=none` (random weights) with
`SFT_EXTRA_ARGS` replacing the depth flags (`--num-layers`, `--linear-attention-freq`, `--moe-layer-freq`, the pipeline
layout) and `TP`, `PP`, `EP`, `CP` set for the smaller node count. It tests the flags and the layout, not the checkpoint.
Without `BASE_CKPT_DIR=none`, and with `--linear-attention-freq` set to the checkpoint's pattern for those first
layers, it loads them from the base checkpoint and tests the checkpoint's keys as well.

## Sites

`DEBUG=1` uses the site's debug settings: `DEBUG_PARTITION`, `DEBUG_MAX_NODES` and `DEBUG_JOB_TIME` (default: `debug`,
4 nodes, 22 minutes, as on Clariden). A recipe larger than the debug partition is checked with them set, for Chonk
(16 nodes) on Clariden:
`DEBUG=1 DEBUG_PARTITION=highprio DEBUG_MAX_NODES=16 DEBUG_JOB_TIME=00:45:00 SBATCH_EXTRA=--qos=highprio2`.

## Continued training: interleaved RL and NTP rounds

The NTP phase of interleaved rounds ([docs/interleaved-ntp.md](../../docs/interleaved-ntp.md)) is an ordinary run of
this backend on a `parts` mix (on-policy traces, pretraining documents, off-policy SFT), with three more task keys:
`validation.root` (named validation sets, one loss each; `mix` takes the mix's `validation/` folder; needs a trainer
with full validation, `megatron_commit`), `lr.schedule` (`cosine` or `constant`) and `ema.alpha` (an EMA of the run's
checkpoints after training, `shared/sft-checkpoint/ema.sh`). `EVAL_ONLY=1` scores the validation sets once and exits;
`DEBUG_SAVE=1` keeps the checkpoints of a debug run. Before submitting:
`bash backends/megatron-sft/config/check.sh <task>` (`DEEP=1` also checks the data in a job).
