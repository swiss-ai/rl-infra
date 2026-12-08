#!/bin/bash
# Native Lean 4 v4.36.0 GRPO launcher with Kimina Lean Server inside the training job.
#
# Reuses restructure@3a4c5f1's in_job.sbatch, server_job.sh, endpoint.sh, and launch.sh BATCH_SCRIPT
# hook, wiring the live Kimina endpoint directly into native `env.lean_kimina.*` (no NeMo-Gym).
#
# Usage:
#   bash experts/lean/scripts/kimina/run_native_v436.sh [task.yaml] [overrides...]
#   DRY_RUN=1 bash experts/lean/scripts/kimina/run_native_v436.sh experts/lean/base.yaml
#   DEBUG=1 GATE_AUDIT=1 bash experts/lean/scripts/kimina/run_native_v436.sh experts/lean/dev/gates/gate_debug.yaml
set -euo pipefail
KIMINA_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${KIMINA_DIR}/../../../.." && pwd)"
TASK="${ROOT}/experts/lean/base.yaml"
if [[ $# -ge 1 && "$1" == *.yaml ]]; then TASK="$(realpath "$1")"; shift; fi

# Keep secrets out of sbatch environment (W&B reads from WANDB_KEY_FILE in driver.sh).
unset WANDB_API_KEY HF_TOKEN OPENAI_API_KEY
source "${ROOT}/sites/load.sh" && rl_infra_load

# Defaults for the isolated Lean v4.36.0 + Mathlib v4.36.0 + Kimina b3c6c3ec stack.
export LEAN_V436_ROOT="${LEAN_V436_ROOT:-${SCRATCH}/lean-v436}"
export KIMINA_INSTALL="${KIMINA_INSTALL:-${LEAN_V436_ROOT}/kimina-install}"
export LEAN_PROJECT="${LEAN_PROJECT:-${LEAN_V436_ROOT}/project}"
export LEAN_TOOLCHAIN="${LEAN_TOOLCHAIN:-${LEAN_V436_ROOT}/elan/toolchains/leanprover--lean4---v4.36.0}"
export REPL_TAG="${REPL_TAG:-v4.36.0}"
export RL_DATA_DIR="${RL_DATA_DIR:-${SCRATCH}}"
export KIMINA_NODE="${KIMINA_NODE:-last}"
export KIMINA_MAX_REPL_USES="${KIMINA_MAX_REPL_USES:-100}"

source "${KIMINA_DIR}/env"
source "${KIMINA_DIR}/pin"
# Override REPL_TAG back to v4.36.0 after sourcing pin (which pins v4.34.0 for legacy Goedel tasks).
export REPL_TAG="v4.36.0"
source "${KIMINA_DIR}/kimina.sh"

if [[ "${DRY_RUN:-0}" != 1 ]]; then
    [[ -x "$(kimina_repl_bin)" ]] || {
        echo "ERROR: no Lean v4.36.0 Kimina install in ${KIMINA_INSTALL} (run Phase 1 setup first)" >&2
        exit 1
    }
fi

rows="${HEADER_ROWS:-${LEAN_V436_ROOT}/data/train_mixed.v436.jsonl}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    [[ -s "${rows}" ]] || {
        echo "ERROR: missing verified v4.36.0 training data ${rows}" >&2
        exit 1
    }
fi

name="${TASK#"${ROOT}"/experts/}"; name="${name%.yaml}"
RUN="${RUN:-${name//\//-}-$(date +%Y%m%d-%H%M%S)}"
[[ "${DEBUG:-0}" == 1 && "${RUN}" != *-DEBUG ]] && RUN="${RUN}-DEBUG"
export RUN

SERVERS="${KIMINA_SERVERS:-4}"
REPLS="${KIMINA_REPLS:-24}"
TOTAL_INFLIGHT="${KIMINA_MAX_INFLIGHT:-$(( SERVERS * REPLS ))}"
ENDPOINT="${LEAN_V436_ROOT}/runs/${RUN}/endpoint"

K="env.lean_kimina"
# Outer double quotes + inner single quotes: keep $(...) unexpanded until driver_command.sh runs on
# the Ray head, then pass env.lean_kimina.kimina_url='http://n1:1120,http://n2:1120,...' to Python
# so Hydra parses commas and colons as a plain string (not a ChoiceSweep; same pattern as run.sh).
args=(
    "${K}.kimina_url=\"'\$(KIMINA_ENDPOINT_FILE=${ENDPOINT} bash ${KIMINA_DIR}/endpoint.sh url)'\""
    "${K}.kimina_api_key=\"'\$(KIMINA_ENDPOINT_FILE=${ENDPOINT} bash ${KIMINA_DIR}/endpoint.sh key)'\""
    "${K}.kimina_max_inflight=${TOTAL_INFLIGHT}"
)

export BATCH_SCRIPT="${KIMINA_DIR}/in_job.sbatch" \
    KIMINA_DIR \
    KIMINA_RL_INFRA="${ROOT}" \
    KIMINA_ENDPOINT_FILE="${ENDPOINT}" \
    KIMINA_HEADER_ROWS="${rows}" \
    KIMINA_SERVERS="${SERVERS}" \
    KIMINA_REPLS="${REPLS}" \
    KIMINA_HEAD_LIMIT="${KIMINA_HEAD_LIMIT:-600}"

echo "Lean v4.36.0 native Kimina: up to ${SERVERS} vLLM-pinned server(s) x ${REPLS} REPLs (max_inflight=${TOTAL_INFLIGHT}, max_uses=${KIMINA_MAX_REPL_USES}); endpoint ${ENDPOINT}"
exec bash "${ROOT}/run.sh" "${TASK}" "${args[@]}" "$@"
