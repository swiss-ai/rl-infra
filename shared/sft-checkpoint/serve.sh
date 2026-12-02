#!/bin/bash
# Serves one HF export of Chonk with vLLM on a whole node (TP1, one data-parallel rank per GPU, expert parallel)
# until the job's time limit or scancel. Once the model is up, in about 10 minutes, its URL is in
# ${SFT_ROOT}/endpoint, where chat.py finds it. It runs inside the stack's container as a one-node job, on any site
# (account, partition and container come from sites/<SITE>.env); from the repository root:
#   MODEL=<HF export> JOB_TIME=04:00:00 JOB_NAME=chonk-serve CHECK_SCRIPT=shared/sft-checkpoint/serve.sh \
#       bash backends/nemo-rl/diagnostics/check_env_job.sh
# Without --enforce-eager one step takes about 22 ms instead of 650 ms. CUDA graph capture needs a Mamba cache
# block per sequence, and vLLM's default of 1024 sequences is more than fit at memory 0.88.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
SFT_ROOT="${SFT_ROOT:-${SCRATCH}/chonk-sft}"
MODEL="${MODEL:?Set MODEL to an HF export of Chonk.}"
PORT="${PORT:-8011}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPUS="$(nvidia-smi -L | wc -l)"
LOG="${SFT_ROOT}/logs/vllm-${SLURM_JOB_ID}.log"
mkdir -p "${SFT_ROOT}/logs" "${SFT_ROOT}/cache/vllm"

# The image's openai (2.7.2) is too old for its own vLLM server (ImportError: NamespaceTool): an overlay of its own.
export PYDEPS="${SFT_ROOT}/pydeps-serve" PYDEPS_PKGS="openai==2.44.0"
bash "${REPO}/backends/nemo-rl/job/pydeps.sh"
export PYTHONPATH="${PYDEPS}:${PYTHONPATH:-}"

# A one-node job gets no Slingshot service: NCCL uses sockets instead of the network plugin. Site-specific NCCL
# settings (e.g. HANGANG's NCCL_PROTO) come with the container's environment (SITE_ENV).
export NCCL_NET_PLUGIN=none NCCL_NET=Socket VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
export TOKENIZERS_PARALLELISM=false HF_HOME="${SFT_ROOT}/cache/hf" VLLM_CACHE_ROOT="${SFT_ROOT}/cache/vllm"
export XDG_CACHE_HOME="${SFT_ROOT}/cache" FLASHINFER_WORKSPACE_BASE="${SFT_ROOT}/cache/flashinfer" TRITON_CACHE_DIR=/tmp/triton

start=$(date +%s)
/usr/bin/python3.12 -c 'from vllm.entrypoints.cli.main import main; main()' serve "${MODEL}" --served-model-name chonk \
    --port "${PORT}" --tensor-parallel-size 1 --data-parallel-size "${GPUS}" --enable-expert-parallel \
    --max-model-len "${MAX_MODEL_LEN}" --gpu-memory-utilization 0.88 --max-num-seqs 256 --max-num-batched-tokens 16384 \
    --trust-remote-code > "${LOG}" 2>&1 &
pid=$!
trap 'kill "${pid}" 2>/dev/null || true' EXIT
until curl -sf "localhost:${PORT}/health" > /dev/null; do
    kill -0 "${pid}" 2>/dev/null || { echo "SERVER_DIED, see ${LOG}"; tail -40 "${LOG}"; exit 1; }
    sleep 10
done
node="${SLURMD_NODENAME:-$(hostname -s)}"
echo "http://${node}:${PORT}" > "${SFT_ROOT}/endpoint"
echo "READY after $(( $(date +%s) - start ))s: http://${node}:${PORT} serves ${MODEL}"
wait "${pid}"
