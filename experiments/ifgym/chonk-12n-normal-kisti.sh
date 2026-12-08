#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/kisti-env.sh"
PYTHON="$(ifgym_kisti_python)"
ifgym_kisti_check_dependencies "${PYTHON}"
ifgym_kisti_validate_inputs chonk "${KISTI_DATASET_ROOT}" "${PYTHON}"

RUN_ID="${RUN_ID:-chonk-12n-kisti-$(date +%Y%m%d-%H%M%S)}"
CACHE_ARGS=()
if [[ "${IFGYM_KISTI_SHARED_DATASET_CACHE:-1}" == 1 ]]; then
  CACHE_ARGS+=(--shared-dataset-cache)
fi
exec "${PYTHON}" "${SCRIPT_DIR}/workflow.py" \
  --model chonk-12n --mode full --dataset full \
  --rollout-save-interval "${KISTI_ROLLOUT_SAVE_INTERVAL:-200}" \
  --phases single multi --site hangang --partition "${KISTI_PARTITION}" \
  --account "${KISTI_ACCOUNT}" --job-time "${KISTI_JOB_TIME:-12:00:00}" \
  --dataset-root "${KISTI_DATASET_ROOT}" --output-root "${KISTI_RUN_ROOT}" \
  --run-id "${RUN_ID}" "${CACHE_ARGS[@]}" "$@"
