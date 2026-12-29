#!/bin/bash
# Build an SFT data mix (mix.py) in a one-node job; the mix lands in ${SFT_OUT}/data/<spec name>/.
#   bash backends/megatron-sft/setup/mix.sh <spec.yaml>             submit (debug partition, 1 node, 90 min)
#   DRY_RUN=1 bash backends/megatron-sft/setup/mix.sh <spec.yaml>   a job that only counts the selection and tokens
# A task reads it with data.root: <spec name> and data.glob: "*__p[0-9]".
# Relative roots resolve under ${SFT_OUT}/data.
set -euo pipefail

# --- Load site settings and resolve the mix output ---
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$(cd "${HERE}/.." && pwd)"
ROOT="$(cd "${BACKEND_DIR}/../.." && pwd)"
SPEC="$(realpath "$1")"
# shellcheck source=/dev/null
source "${ROOT}/sites/load.sh" && rl_infra_load
NAME="$(yq r "${SPEC}" name)"
OUT="${SFT_OUT}/data"; mkdir -p "${OUT}" "${SFT_OUT}/logs"
DRY="${DRY_RUN:+--dry-run}"
echo "mix ${NAME}: ${SPEC} -> ${OUT}/${NAME} ${DRY}"

# --- Submit the one-node mix builder job ---
sbatch --nodes=1 --time="${MIX_TIME:-01:30:00}" --account="${ACCOUNT}" --partition="${MIX_PARTITION:-debug}" \
    --job-name="sft-mix-${NAME}" --output="${SFT_OUT}/logs/%x-%j.out" --chdir="${SFT_OUT}/logs" <<SBATCH
#!/bin/bash
set -euo pipefail
srun --ntasks=1 --cpus-per-task=\${SLURM_CPUS_ON_NODE} --environment="${SFT_EDF}" python3 "${HERE}/mix.py" "${SPEC}" "${OUT}" ${DRY}
SBATCH
