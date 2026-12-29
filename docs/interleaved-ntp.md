# Interleaved RL and NTP rounds

Continued training that alternates two phases (the 2027 plan in swiss-ai/apertus-program#1035, Raphael Kreft: an
NTP phase of SFT and pretraining data combined, then RL):

1. **RL**: one run per expert from the current model M_k, as usual, with the per-step rollout dump on.
2. **NTP**: next-token prediction from M_k on a mix of three parts, giving M_{k+1}:
   - **traces**, on-policy: the RL runs' own correct rollouts, their exact token ids, loss on the tokens the policy
     generated;
   - **documents**: pretraining text as Apertus 2 `document` messages, loss on the payload only (the pretraining
     convention of the Apertus 2 profile: `<|in|>document<|hdr|>TEXT<|/in|>`, no loss on the envelope, long
     documents split into complete messages);
   - **sft**, off-policy: replay of the model's own SFT data.

The RL weights are not trained further: the RL policy enters M_{k+1} only through its traces. Every round starts the
NTP phase from M_k's Megatron checkpoint and the RL runs from its HF export. The first rounds run on MiniChonk (the
5B KDA MoE), from its SFT iteration 4,440.

## Files

| Stage | Command | Writes |
|---|---|---|
| RL | `SFT_EXPORT=<HF(M_k)> RUN=<name> PARTITION=highprio SBATCH_EXTRA=--qos=highprio2 bash run.sh <expert task>`; tasks: `experts/stem/dev/minichonk-traces.yaml`, `experts/tool-use/dev/minichonk-workplace-traces.yaml`, `experts/code/dev/minichonk-code-traces.yaml` (sandbox node first) | `${SCRATCH}/nemo-rl/logs/<name>/exp_NNN/train_data_step<N>.jsonl` |
| traces | `NAME=<round>-stem DUMP=<that log folder> bash backends/megatron-sft/setup/traces.sh [options]` | `${SFT_OUT}/ntp/traces/<name>/{train,validation}/tokens*` |
| documents (once) | `NAME=tranche01-1b TOKENS=1e9 bash backends/megatron-sft/setup/documents.sh` | `${SFT_OUT}/ntp/documents/<name>/...` |
| mix | `bash backends/megatron-sft/setup/mix.sh shared/sft/mixes/minichonk-ntp-r0.yaml` | `${SFT_OUT}/data/<mix>/` with `validation/` and `mix.json` |
| check | `bash backends/megatron-sft/config/check.sh shared/sft/minichonk-ntp-r0.yaml` (`DEEP=1`: the data) | report |
| NTP | `bash run.sh shared/sft/minichonk-ntp-r0.yaml` | `${SFT_OUT}/ckpts/<run>/` |
| EMA (constant LR) | `LR_SCHEDULE=constant EMA_ALPHA=0.1 bash run.sh <task>` chains it; by hand `CKPT=<ckpts> bash shared/sft-checkpoint/ema.sh` | `<ckpts>-ema0.1/` |
| export | `SRC=<ckpts or EMA folder> OUT=<folder> bash shared/sft-checkpoint/export_kda.sh` | HF export for the next RL |
| all of it | `ROUND=r0 bash shared/scripts/ntp/round.sh` (`DRY_RUN=1` prints, `START=<stage>` resumes) | jobs in `${SFT_OUT}/ntp/rounds/<round>.jobs` |

## Data

All three parts are Megatron indexed datasets of one sequence per conversation or document (`tokens.{bin,idx}`) with
float32 loss weights of the same lengths (`tokens.loss_weights.{bin,idx}`), the layout the Apertus SFT trainer
(`--ap-sft --ap-sft-loss-mask auto`) reads per dataset. Weights are unshifted: position i supervises token i.

**Documents** (`setup/documents.py`). Source: tranche_01 of the MegaChonk mixture
(`/ritom/datacache/cscs/swissai/infra01/mixtures/apertus-v2-megachonk-20260908`, stage-1 "main" blend, config in
`control/config.yaml`), the tranche after the one MiniChonk's launcher names for its pretraining (tranche_00). Every
shard gives the same share of its documents, so the sample keeps the blend. A document `<s> ... </s>` (base tokenizer)
becomes `<s> <|in|> document <|hdr|> TEXT <|/in|>` with weight w on TEXT and 0 elsewhere. The base and the instruct
tokenizer share every ordinary token (ids >= 124: vocabulary, merges, normalizer, pretokenizer), so the tokens are
taken as they are; PII placeholders 24/25/26 become the instruct ids 4/5/6, and documents with any other special id
(about 2.5 %, mostly base 10/11, which are `<|out|>`/`<|/out|>` in the instruct tokenizer) are dropped.

**Traces** (`setup/traces.py`). From NeMo-RL's `train_data_step<N>.jsonl` (one row per rollout, every column a batch
of one: `token_ids` and `token_loss_mask` padded to the batch's longest sample, `input_lengths`, `rewards`, and from
async GRPO `task_name` (Gym: `agent_ref`), `prompt_idx`): the exact tokens, weight w on `token_loss_mask` (output
frames and `<|wait|>`; system, prompt and tool results get 0), cut at the last generated token (NeMo-RL appends the
environment's last observation after the final `<|wait|>`, outside any envelope: three tokens in the STEM runs).
Defaults: reward >= 1, finished answers only (last token `<|wait|>`), at most 2 distinct rollouts per prompt (latest
steps first), exact duplicates dropped, 1 % of the prompts held out. The dump needs `env.train_dump_text_only: false`
and, on Gym tasks, `env.should_log_nemo_gym_responses: false` (the three trace tasks set both); it is about 1.4 GB per
step at 2,048 rollouts of up to 16K tokens. In the debug runs (SFT iteration 4,440, 3 steps): STEM 570 of 6,144
rollouts with reward 1 (516 kept, 95 % of their tokens supervised), tool use 500 of 3,072 (121 kept after the
per-prompt cap, 26 % supervised).

**SFT replay**: the staging datasets of the model's SFT run, read through their own masking (no stored weights: the
trainer trains whole output frames and `<|wait|>`).

## The mix: ratios and loss weights

A `parts` spec (`shared/sft/mixes/minichonk-ntp-r0.yaml`) sizes everything from the reference part (traces, read
whole): `ratio: r` gives a part r times its tokens, spread over the part's datasets by `share` (default: their sizes);
a dataset asked for more than it has is read in whole passes plus a random subset. By default (`subset_mode: copy`)
subsets write compact contiguous `.bin` files; pass `ZERO_COPY=1` to `mix.sh` (or `--zero-copy` / `subset_mode: index`)
to write zero-copy `.idx` views with symlinked `.bin` files instead (0 bytes copied, seconds to build; see
`shared/sft/mixes/README.md`). `loss_weight: w` multiplies every
training weight of the part (stored weights are scaled into new files; datasets without stored weights get the
trainer's masking written out times w). The trainer's loss is `sum(w x CE) / count(w > 0)` per batch, so w is the
part's relative weight per supervised token. `mix.json` reports per part the tokens, supervised tokens and the share
of the loss weight. Validation: up to `validation.max_tokens` of each part's held-out data, written with unscaled
weights as `validation/<part>`; the task's `validation.root: mix` scores each as `lm loss validation-<part>`.

## Training options

- `lr.schedule: cosine` (the SFT schedule: 3 % warm-up, cosine to `lr.min`) or `constant` (warm-up, then the peak
  for the whole run).
- `ema.alpha` (with the constant schedule): after training, an EMA of the run's checkpoints (every `save_interval`
  steps; `ema.start`, `ema.stride`) with Megatron-LM-MoE `tools/checkpoint/merge.py` (swiss-ai/Megatron-LM-MoE#49).
  Recipe from swiss-ai/apertus-program#1395 (Andres Nowak, MegaChonk): plain fp32 EMA with bias correction,
  alpha 0.1, about 7 % lower uncheatable BPB than the unmerged checkpoint. Caveats from there: projecting the merge back
  onto the sphere (MD/hypersphere optimizer) made it worse, so it is not done; long spans with flat weights (alpha 0.01
  over many checkpoints, or strides of thousands of steps at a high LR) are worse than no merge; the merge drops the
  optimizer state and the MD gains (the stored weights are the effective ones), so the EMA is for export and RL, and the
  next NTP phase continues from the raw checkpoints. The EMA job writes the merge in the weights' bf16 (the HF export
  then matches the SFT export; `EMA_FP32=1` keeps merge.py's fp32, 2x the size) and names it
  `iter_<last merged iteration>` (merge.py writes `release`; hfconverter exports only an `iter_<N>` folder).
- `validation.root`, `validation.interval`: named validation sets (needs the trainer commit of chonk-sft-v0.4,
  `megatron_commit: 6351f82b5...`, which the NTP tasks set). `EVAL_ONLY=1` scores them once and exits (e.g. M_k's
  losses before the NTP phase).

## Checks and debug runs

`config/check.sh <task>` checks recipe, base checkpoint, data folder and glob, mix report, validation folder and the
trainer's full-validation support, schedule and EMA settings, tokenizer, then prints the DRY_RUN; `DEEP=1` adds
`config/check_mix.py` in a job: index and sizes, weights finite and non-negative, sequence lengths, the Apertus 2
framing of every sampled document message (weight on the payload only) and conversation (weight only on output
frames and `<|wait|>`).

Debug chain (each a debug-partition job):

```bash
Q="PARTITION=highprio SBATCH_EXTRA=--qos=highprio2"
env $Q DEBUG=1 RUN=ntp-debug-stem bash run.sh experts/stem/dev/minichonk-traces.yaml             # 3 RL steps, dump on
env $Q DEBUG=1 RUN=ntp-debug-tool-use bash run.sh experts/tool-use/dev/minichonk-workplace-traces.yaml
NAME=debug-stem DUMP=$SCRATCH/nemo-rl/logs/ntp-debug-stem-DEBUG bash backends/megatron-sft/setup/traces.sh
NAME=debug-tool-use DUMP=$SCRATCH/nemo-rl/logs/ntp-debug-tool-use-DEBUG bash backends/megatron-sft/setup/traces.sh
NAME=debug-50m TOKENS=5e7 VALID_TOKENS=1e6 bash backends/megatron-sft/setup/documents.sh
bash backends/megatron-sft/setup/mix.sh shared/sft/mixes/minichonk-ntp-debug.yaml
DEEP=1 bash backends/megatron-sft/config/check.sh shared/sft/minichonk-ntp-debug.yaml
DEBUG=1 EVAL_ONLY=1 NODES=1 bash run.sh shared/sft/minichonk-ntp-debug.yaml        # M_0's validation losses
DEBUG=1 NODES=1 bash run.sh shared/sft/minichonk-ntp-debug.yaml                    # one epoch (8 steps), validation
DEBUG=1 DEBUG_SAVE=1 NODES=1 LR_SCHEDULE=constant EMA_ALPHA=0.1 EMA_PARTITION=debug \
    bash run.sh shared/sft/minichonk-ntp-debug.yaml                                # checkpoints every 3 steps + EMA
SRC=<ckpts>-ema0.1 OUT=$SCRATCH/megatron-sft/exports/ntp-debug-hf EXPORT_PARTITION=debug bash shared/sft-checkpoint/export_kda.sh
env $Q DEBUG=1 SFT_EXPORT=$SCRATCH/megatron-sft/exports/ntp-debug-hf bash run.sh experts/stem/dev/minichonk-traces.yaml  # RL from it
```

## Things that bit, and where they are handled

- Alps: run.sh's default RL partition is `preemptable` (`RUN_PARTITION`); every RL launch here passes
  `PARTITION=highprio SBATCH_EXTRA=--qos=highprio2` (round.sh does). The QOS highprio2 has a group node cap; a 1-node
  job (MiniChonk NTP fits one node, EP4) on the debug partition starts sooner for checks.
- The scratch purge leaves caches half-deleted: the FLA package of the SFT backend (train.sbatch reinstalls it unless
  `fla.layers` imports) and uv archives without METADATA (delete those archive folders; the Gym venvs rebuild).
- vLLM's chat endpoint renders one dummy message through a chat template even on the Apertus 2 path, and the MiniChonk
  tokenizer has none: the Gym tasks give a minimal template (as the MegaChonk tool-use task).
- `--ap-sft-epochs` refuses `--skip-train`: EVAL_ONLY trains for `--train-iters 1` instead and skips it.

## Open questions

- The token ratio of the three parts and their loss weights (1 : 1 : 1 and 1, 1, 1 by default) are the research
  question of the setup; the knobs are in the mix spec.
- Pretraining evaluations of an NTP model see raw text without the document envelope; the profile's raw-text rule
  (`<|in|>document<|hdr|>TEXT`) would need a wrapper in the pretraining evaluation suite.
- PII placeholders inside document payloads (instruct ids 4-6) are kept; apertus-program#1139 still lists the PII ids as
  open.
