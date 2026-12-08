#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Chonk v3 requires explicit source and staging paths. Legacy versions retain their documented
# export and a small user-owned scratch overlay; no weight shards are copied.
MODEL_VERSION="${KISTI_CHONK_VERSION:-chonk-v3}"
SOURCE_PATH="${KISTI_CHONK_SOURCE:-}"
DESTINATION_PATH="${KISTI_CHONK_STAGE_DIR:-${KISTI_CHONK_MODEL_DIR:-}}"
STAGE_TIME="${KISTI_CHONK_STAGE_TIME:-00:30:00}"
source "${SCRIPT_DIR}/../runtime/kisti-env.sh"
source "${IFGYM_KISTI_INFRA}/experts/instruction-following/scripts/setup/chonk-models.sh"
PYTHON="$(ifgym_kisti_python)"
DRY_ARGS=()
while (($#)); do
  case "$1" in
    --dry-run) DRY_ARGS=(--dry-run); shift ;;
    --model) [[ $# -ge 2 ]] || { echo "--model requires chonk-v1, chonk-v2, or chonk-v3" >&2; exit 2; }; MODEL_VERSION="$2"; shift 2 ;;
    *) echo "Usage: $0 [--model chonk-v1|chonk-v2|chonk-v3] [--dry-run]" >&2; exit 2 ;;
  esac
done
if [[ "$MODEL_VERSION" == chonk-v3 && ( -z "$SOURCE_PATH" || -z "$DESTINATION_PATH" ) ]]; then
  echo "Chonk v3 staging requires explicit KISTI_CHONK_SOURCE and KISTI_CHONK_STAGE_DIR" >&2
  exit 2
fi
SOURCE_PATH="${SOURCE_PATH:-$(ifgym_chonk_export_path kisti "$MODEL_VERSION")}"
DESTINATION_PATH="${DESTINATION_PATH:-$(ifgym_chonk_overlay_path "$MODEL_VERSION")}"
exec "$PYTHON" "${IFGYM_KISTI_INFRA}/../scripts/stage_chonk_job.py" \
  --source "$SOURCE_PATH" --destination "$DESTINATION_PATH" --account "$KISTI_ACCOUNT" \
  --time "$STAGE_TIME" "${DRY_ARGS[@]}"
