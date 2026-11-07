#!/usr/bin/env bash
set -euo pipefail

IFGYM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_INFRA_DIR="$(cd "${IFGYM_DIR}/../.." && pwd)"
IFGYM_BACKEND_DIR="${RL_INFRA_DIR}/backends/nemo-rl/apertus2/ifgym"
WORKSPACE_ROOT="$(cd "${RL_INFRA_DIR}/.." && pwd)"
SCRATCH="${SCRATCH:-/iopsstor/scratch/cscs/${USER}}"
TRAIN_FILE="${SCRATCH}/ifgym-data/v3-multiturn-if-2k/train.jsonl"
VALIDATION_FILE="${SCRATCH}/ifgym-data/v3-multiturn-if-2k/validation.jsonl"
EXPERIMENT="${1:-chonk-12n}"
case "${EXPERIMENT}" in
    *=*) EXPERIMENT=chonk-12n ;;
    *) if [[ $# -gt 0 ]]; then shift; fi ;;
esac
case "${EXPERIMENT}" in
    chonk|chonk-12n) EXPERIMENT=chonk-ifgym-12n-megatron-128x16-16k-async.yaml ;;
    chonk-9n) EXPERIMENT=chonk-ifgym-9n-megatron-128x16-16k-async.yaml ;;
    apertus8b) EXPERIMENT=apertus8b-ifgym-1n-dtensor-128x16-16k-sync.yaml ;;
esac
case "${EXPERIMENT}" in
    chonk-ifgym-*.yaml) MODEL=chonk ;;
    apertus8b-ifgym-*.yaml) MODEL=apertus8b ;;
    *) echo "Usage: $0 [chonk-9n|chonk-12n|apertus8b|experiment.yaml] [NeMo-RL overrides...]" >&2; exit 2 ;;
esac
MODEL_RECIPE="${IFGYM_DIR}/${EXPERIMENT}"
[[ -f "${MODEL_RECIPE}" ]] || { echo "Missing IFGym experiment: ${MODEL_RECIPE}" >&2; exit 1; }
TASK_DIR="$(mktemp -d)"
trap 'rm -rf "${TASK_DIR}"' EXIT

[[ -s "${TRAIN_FILE}" && -s "${VALIDATION_FILE}" ]] || {
    echo "Missing IFGym dataset: ${TRAIN_FILE} or ${VALIDATION_FILE}" >&2
    exit 1
}
if [[ "${MODEL}" == chonk ]]; then
    MODEL_DIR="${SCRATCH}/models/apertus2-chonk-lc-iter3576"
    [[ -s "${MODEL_DIR}/config.json" && -s "${MODEL_DIR}/model.safetensors.index.json" && -s "${MODEL_DIR}/MODELING_SOURCE" ]] || {
        echo "Chonk is not fully staged in ${MODEL_DIR}; run experiments/grpo-chonk/stage_model.sh first." >&2
        exit 1
    }
    MODEL_CHECKOUT="${SCRATCH}/ifgym-nemo-rl-chonk-rollouts/nemo-rl"
else
    MODEL_DIR="/capstor/store/cscs/swissai/infra01/reasoning/models/Apertus-8B-Instruct-2509"
    [[ -s "${MODEL_DIR}/config.json" ]] || { echo "Missing Apertus 8B checkpoint: ${MODEL_DIR}" >&2; exit 1; }
    MODEL_CHECKOUT="${SCRATCH}/ifgym-nemo-rl-8b-rollouts/nemo-rl"
fi
yq merge --overwrite --arrays overwrite "${RL_INFRA_DIR}/envs/ifgym.yaml" \
    "${IFGYM_DIR}/ifgym-baseline.yaml" > "${TASK_DIR}/ifgym.yaml"

export IFGYM_ROOT="${WORKSPACE_ROOT}"
export IFGYM_PREPARED_CHECKOUT=1
export IFGYM_PROJECTS_DIR="${IFGYM_PROJECTS_DIR:-${SCRATCH}/ifgym-nemo-rl}"
export IFGYM_NEMO_RL_DIR="${IFGYM_NEMO_RL_DIR:-${MODEL_CHECKOUT}}"
[[ -f "${IFGYM_NEMO_RL_DIR}/.ifgym-patch-stack" ]] || {
    echo "Missing prepared checkout: ${IFGYM_NEMO_RL_DIR}" >&2
    echo "Prepare one with ${IFGYM_BACKEND_DIR}/prepare_checkout.sh before launching." >&2
    exit 1
}
export IFGYM_EDF_NAME="${IFGYM_EDF_NAME:-nemo-rl-ifgym-${MODEL}-rollouts}"
export RECIPE="${RECIPE:-${MODEL_RECIPE}}"
export PARTITION="${PARTITION:-preemptable}"
export JOB_TIME="${JOB_TIME:-05:00:00}"
export RUN="${RUN:-ifgym-${MODEL}-$(date +%Y%m%d-%H%M%S-%N)}"
export WANDB_PROJECT="${WANDB_PROJECT:-if-gym}"
export WANDB_ENTITY="${WANDB_ENTITY:-nutemmax-epfl}"
export WANDB_KEY_FILE="${WANDB_KEY_FILE:-${HOME}/.wandb_api_key}"

# Serialize setup and submission; the jobs can run concurrently afterwards.
mkdir -p "${SCRATCH}/nemo-rl-apertus2"
exec 9>"${SCRATCH}/nemo-rl-apertus2/ifgym-submit.lock"
flock 9
bash "${RL_INFRA_DIR}/run.sh" "${TASK_DIR}/ifgym.yaml" \
    "++env.nemo_gym.uv_venv_dir=${SCRATCH}/nemo-rl-apertus2/ifgym-venvs/${RUN}" "$@"
