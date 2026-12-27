#!/bin/bash
# Build an SFT data mix (mix.py) in a one-node job; the mix lands in ${SFT_OUT}/data/<spec name>/.
#   bash backends/megatron-sft/setup/mix.sh <spec.yaml>             submit (debug partition, 1 node, 90 min; copy mode)
#   ZERO_COPY=1 bash backends/megatron-sft/setup/mix.sh <spec.yaml> zero-copy .idx views (0 B copied; seconds to build)
#   DRY_RUN=1 bash backends/megatron-sft/setup/mix.sh <spec.yaml>   a job that only counts the selection and tokens
#   AFTER=<job id[:job id...]> bash backends/megatron-sft/setup/mix.sh <spec.yaml>   wait for the jobs writing its data
# A task then reads it with data.root: <spec name> (relative roots resolve under ${SFT_OUT}/data) and data.glob:
# "*__p[0-9]" (a `datasets` spec) or "*__p[0-9][0-9]" (a `parts` spec, NTP; validation.root: mix).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$(cd "${HERE}/.." && pwd)"
ROOT="$(cd "${BACKEND_DIR}/../.." && pwd)"
SPEC="$(realpath "$1")"
# shellcheck source=/dev/null
source "${ROOT}/sites/load.sh" && rl_infra_load
NAME="$(yq r "${SPEC}" name)"
OUT="${SFT_OUT}/data"; mkdir -p "${OUT}" "${SFT_OUT}/logs"
DRY_RUN="${DRY_RUN:-0}"
case "${DRY_RUN}" in 0|1) ;; *) echo "ERROR: DRY_RUN must be 0 or 1 (got '${DRY_RUN}')" >&2; exit 1 ;; esac
MIX_FLAGS=""
[[ "${DRY_RUN}" == 1 ]] && MIX_FLAGS="${MIX_FLAGS} --dry-run"
if [[ -n "${ZERO_COPY+x}" ]]; then
    case "${ZERO_COPY}" in
        1) MIX_FLAGS="${MIX_FLAGS} --zero-copy" ;;
        0) MIX_FLAGS="${MIX_FLAGS} --subset-mode copy" ;;
        *) echo "ERROR: ZERO_COPY must be 0 or 1 (got '${ZERO_COPY}')" >&2; exit 1 ;;
    esac
fi
echo "mix ${NAME}: ${SPEC} -> ${OUT}/${NAME}${MIX_FLAGS}"
read -r -a extra <<< "${MIX_SBATCH_EXTRA:-}"   # e.g. MIX_PARTITION=highprio MIX_SBATCH_EXTRA=--qos=highprio2
sbatch ${extra[@]+"${extra[@]}"} ${AFTER:+--dependency=afterok:${AFTER}} --nodes=1 --time="${MIX_TIME:-01:30:00}" --account="${ACCOUNT}" \
    --partition="${MIX_PARTITION:-debug}" --job-name="sft-mix-${NAME}" --output="${SFT_OUT}/logs/%x-%j.out" \
    --chdir="${SFT_OUT}/logs" <<SBATCH
#!/bin/bash
set -euo pipefail
srun --ntasks=1 --cpus-per-task=\${SLURM_CPUS_ON_NODE} --environment="${SFT_EDF}" python3 "${HERE}/mix.py" "${SPEC}" "${OUT}"${MIX_FLAGS}
SBATCH
