#!/bin/bash
# Standard ray.sub training with a metadata-only Chonk staging preamble inside the allocation.
#SBATCH --exclusive
#SBATCH --dependency=singleton
set -euo pipefail
: "${RAY_SUB:?}" "${EXPERT_DIR:?}" "${IFGYM_MODEL_SOURCE:?}" "${IFGYM_MODEL_STAGE:?}"
python3.11 "$EXPERT_DIR/scripts/setup/stage-model.py" \
    --source "$IFGYM_MODEL_SOURCE" --destination "$IFGYM_MODEL_STAGE"
exec bash "$RAY_SUB"
