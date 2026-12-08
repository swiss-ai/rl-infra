#!/bin/bash
#SBATCH --account=infra01
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --job-name=apertus-flores-r8-b504-align30
#SBATCH --output=%x-%j.out

# Submit from the rl-infra root, or set RL_INFRA_DIR to it.
set -euo pipefail
root="${RL_INFRA_DIR:-${SLURM_SUBMIT_DIR:?Submit with sbatch from the rl-infra root}}"
export MT_SCORER_CONFIG="${root}/experiments/grpo-mt/scorer.flores.align30.json"
export WANDB_PROJECT="${WANDB_PROJECT:-apertus-mt-flores}"
export WANDB_MODE=online
export JOB_TIME=12:00:00
# Submit one allocation at a time under the same name to resume from its checkpoints.
export MT_RUN_NAME="${MT_RUN_NAME:-apertus-flores-r8-b504-align30-checkpointed}"

exec bash "${root}/experiments/grpo-mt/run_apertus_flores.sh" \
    grpo.num_prompts_per_step=63 \
    grpo.num_generations_per_prompt=8 \
    policy.train_global_batch_size=504 \
    loss_fn.reference_policy_kl_penalty=0.01 \
    grpo.max_num_epochs=1 \
    checkpointing.enabled=true \
    checkpointing.save_optimizer=true \
    checkpointing.save_period=5 \
    checkpointing.metric_name=null \
    checkpointing.keep_top_k=2
