#!/bin/bash
# Build an SFT data mix (mix.py) in a one-node job; the mix lands in ${SFT_OUT}/data/<spec name>/.
#   bash backends/megatron-sft/setup/mix.sh <spec.yaml>             submit (debug partition, 1 node, 90 min)
#   DRY_RUN=1 bash backends/megatron-sft/setup/mix.sh <spec.yaml>   a job that only counts the selection and tokens
#   AFTER=<job id[:job id...]> bash backends/megatron-sft/setup/mix.sh <spec.yaml>   wait for the jobs writing its data
# A task reads it with data.root: <spec name> and data.glob: "*__p[0-9]" (`datasets` spec) or
# "*__p[0-9][0-9]" (`parts` spec, e.g. shared/sft/mixes/lc5b-sft-20b-v04.yaml; validation.root: mix).
# Relative roots resolve under ${SFT_OUT}/data.
set -euo pipefail

# --- Load site settings and resolve the mix output ---
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$(cd "${HERE}/.." && pwd)"
ROOT="$(cd "${BACKEND_DIR}/../.." && pwd)"
[[ $# -ge 1 ]] || { echo "Usage: $0 <spec.yaml>" >&2; exit 1; }
SPEC="$(realpath "$1")"
# shellcheck source=/dev/null
source "${ROOT}/sites/load.sh" && rl_infra_load
NAME="$(yq r "${SPEC}" name)"
OUT="${SFT_OUT}/data"; mkdir -p "${OUT}" "${SFT_OUT}/logs"
DRY=""; [[ "${DRY_RUN:-0}" == 1 ]] && DRY="--dry-run"
echo "mix ${NAME}: ${SPEC} -> ${OUT}/${NAME} ${DRY}"

# --- Submit the one-node mix builder job ---
read -r -a extra <<< "${MIX_SBATCH_EXTRA:-}"   # e.g. MIX_PARTITION=highprio MIX_SBATCH_EXTRA=--qos=highprio2
sbatch ${extra[@]+"${extra[@]}"} ${AFTER:+--dependency=afterok:${AFTER}} --nodes=1 --time="${MIX_TIME:-01:30:00}" --account="${ACCOUNT}" \
    --partition="${MIX_PARTITION:-debug}" --job-name="sft-mix-${NAME}" --output="${SFT_OUT}/logs/%x-%j.out" \
    --chdir="${SFT_OUT}/logs" <<SBATCH
#!/bin/bash
set -euo pipefail
srun --ntasks=1 --cpus-per-task=\${SLURM_CPUS_ON_NODE} --environment="${SFT_EDF}" python3 "${HERE}/mix.py" "${SPEC}" "${OUT}" ${DRY}
SBATCH
