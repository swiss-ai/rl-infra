#!/usr/bin/env bash
# Retained one-node Apertus 1.5 8B smoke test; use DRY_RUN=1 to inspect it.
set -euo pipefail
EXPERT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INFRA_ROOT="$(cd "${EXPERT_DIR}/../.." && pwd)"
DEBUG=1 bash "${INFRA_ROOT}/run.sh" "${EXPERT_DIR}/dev/apertus8b-debug.yaml" "$@"
