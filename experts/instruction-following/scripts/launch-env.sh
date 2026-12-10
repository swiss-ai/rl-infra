# IF-Gym launch defaults, sourced by sites/load.sh for this expert before stack.env.
: "${IFGYM_ROOT:=$(cd "${EXPERT_DIR}/../../.." && pwd)}"
if [[ "${SITE:-}" == alps || "${SITE:-}" == cscs ]]; then
    : "${RL_DATA_DIR:=${SCRATCH}/datasets}"
    : "${NEMO_RL_CHECKPOINT_ROOT:=${CAPSTOR_SCRATCH:-/capstor/scratch/cscs/${USER}}/ifgym/checkpoints}"
    : "${NEMO_RL_ROLLOUT_ROOT:=${OUT:-${SCRATCH}/nemo-rl}/rollouts}"
    export NEMO_RL_CHECKPOINT_ROOT NEMO_RL_ROLLOUT_ROOT
else
    : "${RL_DATA_DIR:=${STORE:-/capstor/store/cscs/swissai/infra01}/users/${USER}/datasets}"
fi
: "${CONTAINER_SPEC:=${EXPERT_DIR}/scripts/configs/edf.toml.template}"
: "${NLTK_DATA:=${HOME}/nltk_data}"
export IFGYM_ROOT RL_DATA_DIR CONTAINER_SPEC NLTK_DATA
export GYM_STAGE_SCRIPT="${EXPERT_DIR}/scripts/setup/stage-gym.sh"
if [[ "${IFGYM_PREPARED_CHECKOUT:-0}" == 1 ]]; then
    export PREPARED_CHECKOUT_CHECK="${EXPERT_DIR}/scripts/setup/check-prepared.sh"
    export SKIP_MODEL_STAGE=1
fi
if [[ "${IFGYM_RUNTIME_READY:-0}" == 1 ]]; then
    export RUNTIME_CHECK_SCRIPT="${EXPERT_DIR}/scripts/setup/check-runtime.sh"
fi
[[ -z "${IFGYM_PYDEPS:-}" ]] || export PYDEPS_OVERRIDE="${IFGYM_PYDEPS}"
[[ -z "${IFGYM_CHECKPOINT_DIR:-}" ]] || export NEMO_RL_CHECKPOINT_DIR="${IFGYM_CHECKPOINT_DIR}"
if [[ "${SITE:-}" == hangang ]]; then
    : "${VLLM_CACHE_ROOT:=/tmp/ifgym-vllm-cache}"
    export VLLM_CACHE_ROOT
    for index in "${!SITE_ENV[@]}"; do
        [[ "${SITE_ENV[index]}" == VLLM_CACHE_ROOT=* ]] && SITE_ENV[index]="VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT}"
    done
    SITE_ENV+=(SITE=hangang)
fi
