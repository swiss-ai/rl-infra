#!/bin/bash
# Build a document dataset for NTP mixes (documents.py) in a one-node job: pretraining documents drawn from a folder of
# Megatron shards, as Apertus 2 document messages with loss weights, under ${NTP_DATA}/documents/<NAME>/.
#   NAME=tranche01-1b TOKENS=1e9 bash backends/megatron-sft/setup/documents.sh
# Settings (environment): SOURCE (default: tranche_01 of the MegaChonk mixture, which MiniChonk's pretraining did not
# read), TOKENS, VALID_TOKENS (4e6), SEQ_LEN (16384), LOSS_WEIGHT (1.0), SEED (42); NTP_DATA (default
# ${SFT_OUT}/ntp); DROP_PII=1 (drop documents with a PII placeholder instead of remapping it); WORKERS (64);
# DOC_PARTITION, DOC_TIME. A mix takes the folder as a dataset `source`.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$(cd "${HERE}/.." && pwd)"
ROOT="$(cd "${BACKEND_DIR}/../.." && pwd)"
source "${ROOT}/sites/load.sh" && rl_infra_load
: "${NAME:?NAME=<dataset name>}"; : "${TOKENS:?TOKENS=<training tokens, e.g. 1e9>}"
SOURCE="${SOURCE:-/ritom/datacache/cscs/swissai/infra01/mixtures/apertus-v2-megachonk-20260908/tranche_01}"
NTP_DATA="${NTP_DATA:-${SFT_OUT}/ntp}"
OUT="${NTP_DATA}/documents"; mkdir -p "${OUT}" "${SFT_OUT}/logs"
[[ -d "${SOURCE}" ]] || { echo "ERROR: SOURCE ${SOURCE} not found" >&2; exit 1; }
[[ -f "${TOKENIZER_MODEL}/tokenizer.json" ]] || { echo "ERROR: no tokenizer under ${TOKENIZER_MODEL}; run backends/megatron-sft/setup/setup.sh" >&2; exit 1; }
echo "documents ${NAME}: ${TOKENS} tokens from ${SOURCE} -> ${OUT}/${NAME}"
drop_pii_flag=""; [[ "${DROP_PII:-0}" == 1 ]] && drop_pii_flag="--drop-pii"
read -r -a extra <<< "${DOC_SBATCH_EXTRA:-}"   # e.g. DOC_PARTITION=highprio DOC_SBATCH_EXTRA=--qos=highprio2
sbatch ${extra[@]+"${extra[@]}"} --nodes=1 --time="${DOC_TIME:-01:30:00}" --account="${ACCOUNT}" --partition="${DOC_PARTITION:-debug}" \
    --job-name="ntp-documents-${NAME}" --output="${SFT_OUT}/logs/%x-%j.out" --chdir="${SFT_OUT}/logs" <<SBATCH
#!/bin/bash
set -euo pipefail
srun --ntasks=1 --cpus-per-task=\${SLURM_CPUS_ON_NODE} --environment="${SFT_EDF}" python3 "${HERE}/documents.py" \
    --source "${SOURCE}" --out "${OUT}" --name "${NAME}" --tokens "${TOKENS}" --valid-tokens "${VALID_TOKENS:-4e6}" \
    --seq-len "${SEQ_LEN:-16384}" --tokenizer "${TOKENIZER_MODEL}" --loss-weight "${LOSS_WEIGHT:-1.0}" \
    --seed "${SEED:-42}" --workers "${WORKERS:-64}" ${drop_pii_flag}
SBATCH
