#!/bin/bash
# run.sh calls this instead of source setup for a validated immutable IF runtime.
set -euo pipefail
"${IFGYM_RUNTIME_PYTHON:?runtime verifier interpreter missing}" \
    "${EXPERT_DIR}/scripts/setup/runtime_verifier.py" verify \
    --checkout "$NEMO_RL_DIR" --projects "$PROJECTS_DIR" --scratch "$SCRATCH" --repo "$IFGYM_ROOT"
