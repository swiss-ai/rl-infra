#!/usr/bin/env bash
set -euo pipefail

: "${SLURM_JOB_ID:?Run this file through prepare-clariden.sh}"
: "${IFGYM_ROOT:?Missing IF-Gym checkout}"
: "${IFGYM_RUNTIME_ROOT:?Missing runtime destination}"
INFRA="$IFGYM_ROOT/rl-infra"
export APERTUS2_DIR="$INFRA/backends/nemo-rl/apertus2" SITE=alps
export PROJECTS_DIR="$IFGYM_RUNTIME_ROOT/projects" NEMO_RL_DIR="$IFGYM_RUNTIME_ROOT/nemo-rl"
export IFGYM_PROJECTS_DIR="$PROJECTS_DIR" IFGYM_NEMO_RL_DIR="$NEMO_RL_DIR"
export EDF_NAME="nemo-rl-ifgym-clariden-${SLURM_JOB_ID}"
export IFGYM_EDF_NAME="$EDF_NAME" OUT="$IFGYM_RUNTIME_ROOT/preparation" PYDEPS_GYM=1
export JOB_UV_CACHE_DIR="$IFGYM_RUNTIME_ROOT/uv-cache" UV_CACHE_DIR="$IFGYM_RUNTIME_ROOT/uv-cache"
export PYDEPS="$IFGYM_RUNTIME_ROOT/pydeps" GYM_VENV_DIR="$IFGYM_RUNTIME_ROOT/gym-venvs"
source "$INFRA/sites/load.sh"
rl_infra_load "$APERTUS2_DIR/env"
export SCRATCH IMAGE_WORK="$APERTUS2_IMAGE_MASTER"
[[ ! -e "$NEMO_RL_DIR" ]] || {
    echo "Runtime destination exists; select a fresh IFGYM_RUNTIME_ROOT to preserve existing runtimes" >&2
    exit 2
}
bash "$APERTUS2_DIR/ifgym/prepare_checkout.sh" "$NEMO_RL_DIR"
export IFGYM_PREPARED_CHECKOUT=1
SKIP_VLLM_IMAGE=1 bash "$APERTUS2_DIR/setup.sh"
bash "$APERTUS2_DIR/setup-gym.sh"
srun --ntasks=1 --environment="$EDF_NAME" \
    bash "$APERTUS2_DIR/driver.sh" "$INFRA/experiments/ifgym/verify-clariden.py"
python3 - <<'PY'
import json,os
from pathlib import Path
keys=('IFGYM_NEMO_RL_DIR','IFGYM_PROJECTS_DIR','IFGYM_EDF_NAME')
destination=Path(os.environ['IFGYM_RUNTIME_ROOT'])/'runtime.json'
destination.write_text(json.dumps({key:os.environ[key] for key in keys},indent=2)+'\n')
print('Verified runtime bindings:',destination)
PY
