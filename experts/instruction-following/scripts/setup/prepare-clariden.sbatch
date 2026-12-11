#!/usr/bin/env bash
set -euo pipefail

: "${SLURM_JOB_ID:?Run this file through prepare-clariden.sh}"
: "${IFGYM_ROOT:?Missing IF-Gym checkout}"
: "${IFGYM_RUNTIME_ROOT:?Missing runtime destination}"
INFRA="$IFGYM_ROOT/rl-infra"
export EXPERT_DIR="$INFRA/experts/instruction-following"
export BACKEND_DIR="$INFRA/backends/nemo-rl" SITE=alps
export PROJECTS_DIR="$IFGYM_RUNTIME_ROOT/projects" NEMO_RL_DIR="$IFGYM_RUNTIME_ROOT/nemo-rl"
export IFGYM_PROJECTS_DIR="$PROJECTS_DIR" IFGYM_NEMO_RL_DIR="$NEMO_RL_DIR"
export EDF_NAME="nemo-rl-ifgym-clariden-${SLURM_JOB_ID}"
export IFGYM_EDF_NAME="$EDF_NAME" OUT="$IFGYM_RUNTIME_ROOT/preparation" PYDEPS_GYM=1
export JOB_UV_CACHE_DIR="$IFGYM_RUNTIME_ROOT/uv-cache" UV_CACHE_DIR="$IFGYM_RUNTIME_ROOT/uv-cache"
export PYDEPS="$IFGYM_RUNTIME_ROOT/pydeps" GYM_VENV_DIR="$IFGYM_RUNTIME_ROOT/gym-venvs"
source "$INFRA/sites/load.sh"
rl_infra_load
export PYDEPS_PKGS="$(IFS='|'; echo "${PYDEPS_GYM_PKGS[*]}")${IFGYM_PREPARE_PYDEPS:+|${IFGYM_PREPARE_PYDEPS}}" PYDEPS_PKGS_PY313=""
source "$PIN_FILE"
if [[ -n "${IFGYM_PREPARE_EXPORT:-}" ]]; then
    export PYDEPS_APERTUS2="$SCRATCH/nemo-rl-apertus2/apertus-common-${APERTUS_COMMON_COMMIT:0:9}"
    export PYDEPS_PKGS_PY313="$PYDEPS_APERTUS2"
fi
export SCRATCH IMAGE_WORK="$APERTUS2_IMAGE_MASTER"
[[ ! -e "$NEMO_RL_DIR" ]] || {
    echo "Runtime destination exists; select a fresh IFGYM_RUNTIME_ROOT to preserve existing runtimes" >&2
    exit 2
}
bash "$EXPERT_DIR/scripts/setup/prepare_checkout.sh" "$NEMO_RL_DIR"
export IFGYM_PREPARED_CHECKOUT=1
SKIP_VLLM_IMAGE=1 bash "$BACKEND_DIR/setup/setup.sh"
if [[ ${IFGYM_PREPARE_QWEN_COMPAT:-0} == 1 ]]; then
    patch="$EXPERT_DIR/scripts/setup/patches/0001-qwen-postprocess-compat.patch"
    git -C "$BRIDGE_DIR" apply --index "$patch"
    sha256sum "$patch" > "$IFGYM_RUNTIME_ROOT/qwen-bridge-patch.sha256"
fi
bash "$BACKEND_DIR/setup/setup-gym.sh"
if [[ -n "${IFGYM_PREPARE_EXPORT:-}" ]]; then
    export DST="$IFGYM_RUNTIME_ROOT/models/$(basename "$IFGYM_PREPARE_EXPORT")"
    python3.11 "$EXPERT_DIR/scripts/setup/stage-model.py" \
        --source "$IFGYM_PREPARE_EXPORT" --destination "$DST"
    export IFGYM_CHONK_MODEL_DIR="$DST"
fi
if [[ -n "${IFGYM_PREPARE_DATA_ROOT:-}" ]]; then
    : "${IFGYM_PREPARE_WRAPPED_ROOT:?Choose the personal persistent wrapped-data destination}"
    DATA_ARGS=(--generated-root "$IFGYM_PREPARE_DATA_ROOT" --output-root "$IFGYM_PREPARE_WRAPPED_ROOT")
    [[ "${IFGYM_PREPARE_ALL_CONVERSATIONS:-0}" != 1 ]] || DATA_ARGS+=(--all-conversations)
    srun --ntasks=1 --environment="$EDF_NAME" bash "$BACKEND_DIR/job/driver.sh" \
        "$EXPERT_DIR/scripts/prepare_datasets.py" "${DATA_ARGS[@]}"
fi
srun --ntasks=1 --environment="$EDF_NAME" \
    bash "$BACKEND_DIR/job/driver.sh" "$EXPERT_DIR/scripts/setup/check-gpu.py"
python3 - <<'PY'
import json,os
from pathlib import Path
keys=('IFGYM_NEMO_RL_DIR','IFGYM_PROJECTS_DIR','IFGYM_EDF_NAME','IFGYM_CHONK_MODEL_DIR')
destination=Path(os.environ['IFGYM_RUNTIME_ROOT'])/'runtime.json'
destination.write_text(json.dumps({key:os.environ[key] for key in keys if key in os.environ},indent=2)+'\n')
print('Verified runtime bindings:',destination)
PY
