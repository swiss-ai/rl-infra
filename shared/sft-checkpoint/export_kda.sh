#!/bin/bash
# Megatron checkpoint of a KDA model (MiniChonk: an SFT/NTP run's iteration or an EMA of it) -> Hugging Face export that
# the RL recipes take as `sft_export` (SFT_EXPORT=<OUT> bash run.sh <task>). Two steps in one job (export_kda.sbatch):
#   1. swiss-ai/hfconverter at HFCONV_KDA_COMMIT (c28ed66, branch kda-marin-exact: the export of
#      models/SFT/minichonk-5b-sft-iter4440), Stage 2 (torch_dist -> safetensors, every shard verified bitwise),
#      tokenizer Apertus_2_instruct (TOKENIZER_MODEL, the SFT data's);
#   2. the RL-source layout of that export: config.json with auto_map AutoConfig only and without
#      moe_router_enable_expert_bias (backends/nemo-rl/setup/stage_model.sh adds the modeling code and auto_map),
#      README.md with the source and the job.
#   SRC=<checkpoint root (tracker) or iter_N folder> OUT=<new folder> [AFTER=<job id>] bash shared/sft-checkpoint/export_kda.sh
# The root's iteration is read when the job starts, so AFTER can be the training or EMA job that writes it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
BACKEND_DIR="${ROOT}/backends/megatron-sft"
source "${ROOT}/sites/load.sh" && rl_infra_load
: "${SRC:?SRC=<checkpoint root or iter_N folder>}"; : "${OUT:?OUT=<new export folder>}"
[[ ! -e "${OUT}" || -z "$(ls -A "${OUT}" 2>/dev/null)" ]] || { echo "ERROR: ${OUT} is not empty" >&2; exit 1; }
HFCONV_KDA_COMMIT="${HFCONV_KDA_COMMIT:-c28ed66}"
HFCONV_KDA_DIR="${HFCONV_KDA_DIR:-${PROJECTS_DIR}/hfconverter-kda}"
# The exporter's image (built by hfconverter cluster/container/build_container.sbatch), kept on capstor.
HF_EXPORT_IMAGE="${HF_EXPORT_IMAGE:-/capstor/store/cscs/swissai/infra01/users/${USER}/containers/apertus2-hf.sqsh}"
[[ -d "${HFCONV_KDA_DIR}/.git" ]] || git clone -q https://github.com/swiss-ai/hfconverter.git "${HFCONV_KDA_DIR}"
if [[ "$(git -C "${HFCONV_KDA_DIR}" rev-parse --short=7 HEAD)" != "${HFCONV_KDA_COMMIT:0:7}" ]]; then
    git -C "${HFCONV_KDA_DIR}" cat-file -e "${HFCONV_KDA_COMMIT}^{commit}" 2>/dev/null || git -C "${HFCONV_KDA_DIR}" fetch -q origin
    git -C "${HFCONV_KDA_DIR}" -c advice.detachedHead=false checkout -q "${HFCONV_KDA_COMMIT}"
fi
[[ -f "${HF_EXPORT_IMAGE}" ]] || { echo "ERROR: exporter image ${HF_EXPORT_IMAGE} not found (HF_EXPORT_IMAGE)" >&2; exit 1; }
mkdir -p "${SFT_OUT}/logs" "${SFT_OUT}/configs"
HF_ENV="${SFT_OUT}/configs/hf-export.toml"
cat > "${HF_ENV}" <<EOF
image = "${HF_EXPORT_IMAGE}"
mounts = ["/capstor:/capstor", "/users:/users", "/iopsstor:/iopsstor"]
workdir = "${HFCONV_KDA_DIR}"
writable = true

[env]
PMIX_MCA_psec = "native"

[annotations]
com.hooks.cxi.enabled = "false"
EOF
read -r -a extra <<< "${EXPORT_SBATCH_EXTRA:-}"
job="$(sbatch --parsable ${AFTER:+--dependency=afterok:${AFTER}} --nodes=1 --time="${EXPORT_TIME:-01:00:00}" \
    --account="${ACCOUNT}" --partition="${EXPORT_PARTITION:-${DEFAULT_PARTITION}}" --job-name="sft-export-$(basename "${OUT}")" \
    --output="${SFT_OUT}/logs/%x-%j.out" \
    --export=ALL,SRC="${SRC}",OUT="${OUT}",REPO="${HFCONV_KDA_DIR}",HF_ENV="${HF_ENV}",TOKENIZER_DIR="${TOKENIZER_MODEL}",VERIFY_LOAD="${VERIFY_LOAD:-0}" \
    ${extra[@]+"${extra[@]}"} "${HERE}/export_kda.sbatch")"
echo "export: job ${job}${AFTER:+ (after ${AFTER})}: ${SRC} -> ${OUT}; log ${SFT_OUT}/logs/sft-export-$(basename "${OUT}")-${job}.out"
