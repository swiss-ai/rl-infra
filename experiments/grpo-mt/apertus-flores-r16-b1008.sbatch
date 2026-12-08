#!/bin/bash
#SBATCH --account=infra01
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --job-name=apertus-flores-r16-b1008
#SBATCH --output=%x-%j.out

# Submit from the rl-infra root, or set RL_INFRA_DIR to it.
set -euo pipefail
root="${RL_INFRA_DIR:-${SLURM_SUBMIT_DIR:?Submit with sbatch from the rl-infra root}}"
export WANDB_PROJECT="${WANDB_PROJECT:-apertus-mt-flores}"
export WANDB_MODE=online
export MT_RUN_NAME="apertus-flores-r16-b1008-${SLURM_JOB_ID:?Run this script with sbatch}"

exec bash "${root}/experiments/grpo-mt/run_apertus_flores.sh" \
    grpo.num_prompts_per_step=63 \
    grpo.num_generations_per_prompt=16 \
    policy.train_global_batch_size=1008 \
    loss_fn.reference_policy_kl_penalty=0.01
