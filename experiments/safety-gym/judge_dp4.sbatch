#!/bin/bash
# One gpt-oss-safeguard-120b judge node using all four GPUs (data-parallel 4). The stock judge.sh
# serves on one GPU only; with more rollout nodes the judge becomes the bottleneck.
# Submit one job per judge node, then put the node names into resume_balanced.sh.
#SBATCH --account=in0138
#SBATCH --partition=intTest
#SBATCH --comment=field=nlp;appl=vllm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=72:00:00
#SBATCH --output=/scratch/hanint14/safetygym/runs/slurm/%j-%x.out
set -uo pipefail
IMG=/appsdata/hanint14/sml/images/vllm-v0.32.0-cu129-arm64.sqsh
J=${SAFETY_JUDGE_DIR:-/scratch/hanint14/models/gpt-oss-safeguard-120b}
NAME=${SAFETY_JUDGE_MODEL:-hanint14/openai/gpt-oss-safeguard-120b}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NCCL_NET=Socket NCCL_NET_PLUGIN=none NCCL_PROTO=^LL128 no_proxy="*" NO_PROXY="*"
echo "Judge ${NAME}: http://$(hostname):8080/v1 (job ${SLURM_JOB_ID})"
exec srun --nodes=1 --ntasks=1 --cpus-per-task=${SLURM_CPUS_ON_NODE:-288} --container-image=$IMG --container-writable \
  --container-mounts=/scratch/hanint14:/scratch/hanint14 --container-env=HF_HUB_OFFLINE,TRANSFORMERS_OFFLINE,NCCL_NET,NCCL_NET_PLUGIN,NCCL_PROTO,no_proxy,NO_PROXY \
  bash -c "pip uninstall -y torchcodec >/dev/null 2>&1; exec vllm serve $J --served-model-name $NAME --host 0.0.0.0 --port 8080 --tensor-parallel-size 1 --data-parallel-size 4 --max-model-len 32768"
