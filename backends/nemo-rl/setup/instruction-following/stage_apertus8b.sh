#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../../../../.." && pwd)"
USER_NAME="${USER:?USER must be set}"
SRC="${IFGYM_APERTUS8B_MODEL_SRC:-/capstor/store/cscs/swissai/infra01/reasoning/models/Apertus-8B-Instruct-2509}"
SCRATCH_ROOT="${SCRATCH:-/iopsstor/scratch/cscs/${USER_NAME}}"
DST="${IFGYM_APERTUS_MODEL_DIR:-${IFGYM_APERTUS8B_MODEL_DIR:-${SCRATCH_ROOT}/models/Apertus-8B-Instruct-2509}}"

exec "${REPO_ROOT}/kisti-docs/ifgym/transfer/transfer.sh" stage-in "${SRC}" "${DST}" "$@"
