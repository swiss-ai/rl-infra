#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/users/emma_anastassova/miniconda3/envs/ifgym/bin/python}"
RUN_ID="${RUN_ID:-chonk-9n-normal-$(date +%Y%m%d-%H%M%S)}"

exec "${PY}" "${SCRIPT_DIR}/workflow.py" \
  --model chonk-9n \
  --mode full \
  --dataset full \
  --phases single multi \
  --partition normal \
  --run-id "${RUN_ID}" \
  "$@"
