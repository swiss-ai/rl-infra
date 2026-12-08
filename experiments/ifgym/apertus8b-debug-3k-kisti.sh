#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KISTI_PARTITION="${KISTI_PARTITION:-normal}"
source "${SCRIPT_DIR}/kisti-env.sh"
DATASET_ROOT="${KISTI_DEBUG_3K_DATASET_ROOT:-${KISTI_APPDATA}/datasets/ifgym/outputs/rl-debug-3k}"
PYTHON="$(ifgym_kisti_python)"
ifgym_kisti_check_dependencies "${PYTHON}"
ifgym_kisti_validate_inputs apertus8b "${DATASET_ROOT}" "${PYTHON}"
PHASES_CSV="${IFGYM_PHASES:-single,multi}"
RUN_ID="${RUN_ID:-apertus8b-debug-3k-kisti-$(date +%Y%m%d-%H%M%S)}"
IFS=, read -r -a PHASES <<< "${PHASES_CSV}"
ARGS=(--model apertus8b --mode debug --dataset debug --phases "${PHASES[@]}"
      --single-allocation --final-checkpoint-only --allow-unarchived
      --rollout-save-interval "${KISTI_ROLLOUT_SAVE_INTERVAL:-0}"
      --site hangang --partition "${KISTI_PARTITION}" --account "${KISTI_ACCOUNT}"
      --job-time "${KISTI_DEBUG_JOB_TIME:-05:00:00}" --dataset-root "${DATASET_ROOT}"
      --output-root "${KISTI_RUN_ROOT}" --run-id "${RUN_ID}")
if [[ "${IFGYM_KISTI_SHARED_DATASET_CACHE:-1}" == 1 ]]; then
    ARGS+=(--shared-dataset-cache)
fi
if [[ "${IFGYM_KISTI_EAGER_VLLM:-1}" == 1 ]]; then ARGS+=(--eager-vllm); fi
if [[ "${IFGYM_KISTI_REUSE_GYM_ENVIRONMENT:-1}" == 1 ]]; then
    ARGS+=(--reusable-gym-environment)
fi
if [[ "${IFGYM_RESUME:-0}" == 1 ]]; then ARGS+=(--resume); fi
ARGS+=("$@")
exec "${PYTHON}" "${SCRIPT_DIR}/workflow.py" "${ARGS[@]}"
