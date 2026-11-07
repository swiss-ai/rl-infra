#!/bin/bash
#SBATCH --job-name=ifgym-credit-cpu
#SBATCH --account=infra01
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --environment=/users/emma_anastassova/.edf/ifgym.toml
#SBATCH --output=/iopsstor/scratch/cscs/%u/ifgym-credit-cpu-%j.out

# CPU validation of the current IFGym/NeMo-RL patch prototype. This does not
# start a Gym service, load a model, or run a NeMo-RL optimizer step.
set -euo pipefail

IFGYM_ROOT="${IFGYM_ROOT:-/users/emma_anastassova/if-gym}"
IFGYM_PYTHON="${IFGYM_PYTHON:-/users/emma_anastassova/miniconda3/envs/ifgym/bin/python}"
TEST_DIR="${IFGYM_ROOT}/rl-infra/backends/nemo-rl/apertus2/ifgym"
PATCH_DIR="${IFGYM_ROOT}/rl-infra/backends/nemo-rl/apertus2/patches/nemo-rl"
[[ -x "${IFGYM_PYTHON}" ]] || { echo "Missing Python: ${IFGYM_PYTHON}" >&2; exit 1; }
[[ -d "${TEST_DIR}" ]] || { echo "Missing IFGym test directory: ${TEST_DIR}" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
cd "${IFGYM_ROOT}"
"${IFGYM_PYTHON}" -m pytest -q -p no:cacheprovider "${TEST_DIR}/tests" \
    "${IFGYM_ROOT}/Gym/resources_servers/ifgym/tests/test_prepare_nemogym_dataset.py"

# Run the tests shipped inside the patches, using only their newly added files.
patch_test_dir="$(mktemp -d "${TMPDIR:-/tmp}/ifgym-patch-test.XXXXXXXX")"
trap 'rm -rf "${patch_test_dir}"' EXIT
(
    cd "${patch_test_dir}"
    git apply --include=nemo_rl/experience/ifgym_turn_rewards.py \
        --include=tests/unit/experience/test_ifgym_turn_rewards.py \
        "${PATCH_DIR}/0034-Gym-carry-IFGym-turn-rewards.patch"
    git apply --include=nemo_rl/algorithms/ifgym_per_turn_grpo.py \
        --include=nemo_rl/algorithms/ifgym_grpo_adapter.py \
        --include=tests/unit/algorithms/test_ifgym_grpo_adapter.py \
        "${PATCH_DIR}/0035-IFGym-per-turn-GRPO.patch"
    PYTHONPATH="${patch_test_dir}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${IFGYM_PYTHON}" -m pytest -q -p no:cacheprovider "${patch_test_dir}/tests"
)
