#!/usr/bin/env bash
set -euo pipefail

# Edit settings here. Keep RUN, OUT, dataset source, and validation size fixed
# across resumes. The judge endpoint must remain alive through the allocation.
RUN="msafetemp-chonk-16k-b50ms-kl"
JUDGE_KIND="oss"
# Three judge nodes from judge_dp4.sbatch (own set for this run): two for the harmful route, one for the benign route.
JUDGE_URL="http://node2035:8080/v1"
JAILBREAK_JUDGE_URLS="http://node2035:8080/v1,http://node2060:8080/v1"
BENIGN_JUDGE_URL="http://node2061:8080/v1"
# 30 nodes: 8 trainer (unchanged) + 22 rollout. In the first run 70-77% of a step was rollout wait.
SAFETY_NODES=30
SAFETY_ROLLOUT_NODES=22
# node2062: DeepEP dispatch timeout on the first optimizer step of job 1333788 (trainer rank 8, cxi0).
EXCLUDE_NODES=node2062
PARTITION="intTest"
JOB_TIME="24:00:00"
CHECKPOINT_DEADLINE="00:23:30:00"
VALIDATION_SAMPLES=500
OUT="/scratch/hanint14/safetygym/runs"
SAFETY_CHONK_MODEL="/scratch/hanint14/models/chonk-lc-16k-v0.2-iter_0018315-ifgym"
TRAIN_IMAGE="/scratch/hanint14/images/nemo-rl-apertus2-cfcfede4-ucclfix.sqsh"
# Balanced view from build_balanced_data.py: 25% benign in every prompt-length bin, short direct prompts,
# benign rows tagged response_policy_mapped=refuse_then_redirect, validation with or_val_* agents.
# 50% benign in every length bin; MSafeTemp only: adds short direct prompts made by the MSafeTemp pipeline from
# WildGuardMix train short harmful prompts (R9), 16 languages; no raw outside prompts. Monitors or_val_orbench80k, or_val_wjb_vanilla, jailbreak_val_orbench_toxic.
SAFETY_DATA_SOURCE="/scratch/hanint14/datasets/msafetemp-safetygym-balanced-b50-ms"
SAFETY_DATA_PREBUILT=1
# Staged Gym copy that contains the refuse_then_redirect policy (same commit and venv as the first run).
SAFETY_GYM_DIR="/scratch/hanint14/safetygym/Gym-6cdaeea52b25e2a48a2477ba2f8fffcf7113b2ee-orfix-py312"
# KL test: same data as b50ms with a KL penalty to the starting (SFT) policy; checkpoints at 25/50/75/100.
MAX_STEPS=100
WANDB_PROJECT="safety-gym"
WANDB_ENTITY="nutemmax-epfl"
WANDB_KEY_FILE="/scratch/hanint14/safetygym/runs/private/wandb.key"

if (( $# != 0 )); then
  echo "This launcher takes no arguments; edit its settings at the top." >&2
  exit 2
fi
export RUN JUDGE_KIND JUDGE_URL PARTITION JOB_TIME CHECKPOINT_DEADLINE
export SAFETY_DATA_PREBUILT SAFETY_GYM_DIR
export JAILBREAK_JUDGE_URLS BENIGN_JUDGE_URL SAFETY_NODES SAFETY_ROLLOUT_NODES
export EXCLUDE_NODES
export VALIDATION_SAMPLES OUT SAFETY_CHONK_MODEL TRAIN_IMAGE SAFETY_DATA_SOURCE WANDB_PROJECT WANDB_ENTITY WANDB_KEY_FILE
if [[ -n "${WANDB_PROJECT}" && -z "${WANDB_API_KEY:-}" && ! -r "${WANDB_KEY_FILE}" ]]; then
  echo "W&B is enabled; provide a readable key at WANDB_KEY_FILE or set WANDB_API_KEY." >&2
  exit 2
fi
SLURM_USER="${USER:-hanint14}"
if ! active="$(timeout 10s squeue -h -u "${SLURM_USER}" -n "nrl-${RUN}" -o "%i %T")"; then
  echo "Could not check Slurm for ${RUN}; refusing to submit." >&2
  exit 1
fi
if [[ -n "${active}" ]]; then
  echo "${RUN} already has an active Slurm job; not submitting another:" >&2
  printf '%s\n' "${active}" >&2
  exit 0
fi
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "${HERE}/run.sh" --check "${RUN}" "grpo.max_num_steps=${MAX_STEPS}" "checkpointing.save_period=25" "grpo.skip_reference_policy_logprobs_calculation=false" "loss_fn.reference_policy_kl_penalty=0.1"
exec bash "${HERE}/run.sh" --submit "${RUN}" "grpo.max_num_steps=${MAX_STEPS}" "checkpointing.save_period=25" "grpo.skip_reference_policy_logprobs_calculation=false" "loss_fn.reference_policy_kl_penalty=0.1"
