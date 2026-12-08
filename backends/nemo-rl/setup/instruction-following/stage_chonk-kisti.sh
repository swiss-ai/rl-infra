#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Editable defaults: chonk-v1 or chonk-v2. Empty paths select the documented
# export and a small user-owned scratch overlay; no weight shards are copied.
MODEL_VERSION="${KISTI_CHONK_VERSION:-chonk-v2}"
SOURCE_PATH="${KISTI_CHONK_SOURCE:-}"
DESTINATION_PATH="${KISTI_CHONK_STAGE_DIR:-${KISTI_CHONK_MODEL_DIR:-}}"
STAGE_TIME="${KISTI_CHONK_STAGE_TIME:-00:30:00}"
source "${SCRIPT_DIR}/../../job/instruction-following/kisti-env.sh"
source "${IFGYM_KISTI_INFRA}/backends/nemo-rl/setup/instruction-following/chonk-models.sh"
PYTHON="$(ifgym_kisti_python)"
DRY_ARGS=()
while (($#)); do
  case "$1" in
    --dry-run) DRY_ARGS=(--dry-run); shift ;;
    --model) [[ $# -ge 2 ]] || { echo "--model requires chonk-v1 or chonk-v2" >&2; exit 2; }; MODEL_VERSION="$2"; shift 2 ;;
    *) echo "Usage: $0 [--model chonk-v1|chonk-v2] [--dry-run]" >&2; exit 2 ;;
  esac
done
SOURCE_PATH="${SOURCE_PATH:-$(ifgym_chonk_export_path kisti "$MODEL_VERSION")}"
DESTINATION_PATH="${DESTINATION_PATH:-$(ifgym_chonk_overlay_path "$MODEL_VERSION")}"
exec "$PYTHON" "${IFGYM_KISTI_INFRA}/../scripts/stage_chonk_job.py" \
  --source "$SOURCE_PATH" --destination "$DESTINATION_PATH" --account "$KISTI_ACCOUNT" \
  --time "$STAGE_TIME" "${DRY_ARGS[@]}"
