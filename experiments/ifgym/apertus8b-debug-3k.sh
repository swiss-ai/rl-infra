#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/users/emma_anastassova/miniconda3/envs/ifgym/bin/python}"
DATASET_ROOT="${IFGYM_DATASET_ROOT:-/iopsstor/scratch/cscs/emma_anastassova/datasets/ifgym/outputs/rl-debug-3k}"
PHASES_CSV="${IFGYM_PHASES:-single,multi}"
RUN_ID="${RUN_ID:-apertus8b-debug-3k-$(date +%Y%m%d-%H%M%S)}"
IFS=, read -r -a PHASES <<< "${PHASES_CSV}"
ARGS=(--model apertus8b --mode debug --dataset debug --dataset-root "${DATASET_ROOT}" --phases "${PHASES[@]}" --run-id "${RUN_ID}")
if [[ "${IFGYM_RESUME:-0}" == 1 ]]; then
  ARGS+=(--resume)
fi
ARGS+=("$@")

exec "${PY}" "${SCRIPT_DIR}/workflow.py" "${ARGS[@]}"
