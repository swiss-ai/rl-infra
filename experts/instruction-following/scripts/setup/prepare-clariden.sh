#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export IFGYM_ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
export IFGYM_RUNTIME_ROOT="${IFGYM_RUNTIME_ROOT:-${SCRATCH:-/iopsstor/scratch/cscs/${USER}}/ifgym-runtime/clariden}"
if [[ -z "${IFGYM_APERTUS_MODEL_DIR:-}" ]]; then
    source "$SCRIPT_DIR/chonk-models.sh"
    export IFGYM_PREPARE_EXPORT="${IFGYM_PREPARE_EXPORT:-$(ifgym_chonk_export_path clariden chonk-v3)}"
fi
[[ $# == 0 || ( $# == 1 && $1 == --dry-run ) ]] || {
    echo "Usage: $0 [--dry-run]; override IFGYM_RUNTIME_ROOT to prepare a fresh runtime" >&2
    exit 2
}
COMMAND=(sbatch --parsable --job-name=ifgym-clariden-prepare --nodes=1 --ntasks=1
         --cpus-per-task=4 --gpus-per-node=4 --time="${IFGYM_PREPARE_TIME:-00:30:00}"
         --account="${CLARIDEN_ACCOUNT:-infra01}" --partition="${CLARIDEN_PARTITION:-highprio}"
         --qos="${CLARIDEN_QOS:-highprio2}" --export=ALL
         --output="$IFGYM_RUNTIME_ROOT/prepare-%j.out" "$SCRIPT_DIR/prepare-clariden.sbatch")
if [[ ${1:-} == --dry-run ]]; then
    printf 'IFGYM_ROOT=%q IFGYM_RUNTIME_ROOT=%q IFGYM_PREPARE_EXPORT=%q ' "$IFGYM_ROOT" "$IFGYM_RUNTIME_ROOT" "${IFGYM_PREPARE_EXPORT:-}"
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
mkdir -p "$IFGYM_RUNTIME_ROOT"
exec "${COMMAND[@]}"
