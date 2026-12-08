#!/bin/bash
#SBATCH --job-name=lean-v436-beq-plus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=00:15:00
set -euo pipefail

# Parameterized BEq+ Slurm batch job (reuses experts/lean/scripts/kimina/kimina.sh).
# Submit with: sbatch --account=infra01 --partition=highprio --qos=highprio2 experts/lean/scripts/decontam/run_beq_plus.sbatch
DECONTAM_DIR="$(cd "$(dirname "$0")" && pwd)"
KIMINA_DIR="$(cd "${DECONTAM_DIR}/../kimina" && pwd)"

export LEAN_V436_ROOT="${LEAN_V436_ROOT:-${SCRATCH}/lean-v436}"
export KIMINA_INSTALL="${KIMINA_INSTALL:-${LEAN_V436_ROOT}/kimina-install}"
export LEAN_PROJECT="${LEAN_PROJECT:-${LEAN_V436_ROOT}/project}"
export LEAN_TOOLCHAIN="${LEAN_TOOLCHAIN:-${LEAN_V436_ROOT}/elan/toolchains/leanprover--lean4---v4.36.0}"
export REPL_TAG="${REPL_TAG:-v4.36.0}"
export LEAN_KIMINA_DIR="${KIMINA_DIR}"
export KIMINA_MAX_REPL_USES="${KIMINA_MAX_REPL_USES:-100}"

source "${KIMINA_DIR}/kimina.sh"

STAGE_DIR="/dev/shm/lean-v436-beq-${SLURM_JOB_ID}"
mkdir -p "${LEAN_V436_ROOT}/logs"
cleanup() {
    if [[ -n "${KIMINA_PID:-}" ]]; then
        kill "${KIMINA_PID}" 2>/dev/null || true
        wait "${KIMINA_PID}" 2>/dev/null || true
    fi
    rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

ulimit -c 0
kimina_stage "${STAGE_DIR}"

CONFINE=no
if kimina_confinable; then CONFINE=yes; fi
PORT=18940
API_KEY="beq-${SLURM_JOB_ID}"
HEADER=$'import Mathlib\nimport Aesop'
kimina_serve 127.0.0.1 "${PORT}" 128 "${HEADER}" "${API_KEY}" "${LEAN_V436_ROOT}/logs/kimina_beq_${SLURM_JOB_ID}.log" "${CONFINE}"
kimina_wait "http://127.0.0.1:${PORT}" 300

export KIMINA_URL="http://127.0.0.1:${PORT}"
export KIMINA_API_KEY="${API_KEY}"
export BEQ_INFLIGHT=128
export PYTHONUNBUFFERED=1

"${KIMINA_INSTALL}/venv/bin/python" "${DECONTAM_DIR}/run_beq_plus.py" \
    "${LEAN_V436_ROOT}/data/stage1_curated_candidates.jsonl" \
    "${LEAN_V436_ROOT}/data/stage2_beq_plus_results.jsonl" \
    "${LEAN_V436_ROOT}/data/stage2_beq_plus_summary.json"
