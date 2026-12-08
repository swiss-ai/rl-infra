#!/usr/bin/env bash
set -euo pipefail

# Default curriculum: all single-turn full-data examples, then mixed random/correlated.
# Set IFGYM_RESUME=1 with the existing RUN_ID to append phases after a completed run.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/users/emma_anastassova/miniconda3/envs/ifgym/bin/python}"
DATASET="${IFGYM_DATASET:-full}"
PHASES_CSV="${IFGYM_PHASES:-single,multi}"
RUN_ID="${RUN_ID:-apertus8b-debug-$(date +%Y%m%d-%H%M%S)}"
IFS=, read -r -a PHASES <<< "${PHASES_CSV}"
ARGS=(--model apertus8b --mode debug --dataset "${DATASET}" --phases "${PHASES[@]}" --run-id "${RUN_ID}")
if [[ "${IFGYM_RESUME:-0}" == 1 ]]; then
  ARGS+=(--resume)
fi
ARGS+=("$@")

exec "${PY}" "${SCRIPT_DIR}/workflow.py" "${ARGS[@]}"
