#!/bin/bash
# Megatron checkpoint of a KDA model (MiniChonk / KDA 5B: an SFT/NTP run's iteration or an EMA of it) -> Hugging Face
# export that the RL recipes take as `sft_export` (SFT_EXPORT=<OUT> bash run.sh <task>). Two steps in one job
# (export_kda.sbatch):
#   1. swiss-ai/hfconverter at HFCONV_KDA_COMMIT (c28ed66, branch kda-marin-exact: the export of
#      models/SFT/minichonk-5b-sft-iter4440), Stage 2 (torch_dist -> safetensors, every shard verified bitwise),
#      tokenizer Apertus_2_instruct (TOKENIZER_DIR / TOKENIZER_MODEL, the SFT data's);
#   2. the RL-source layout of that export: config.json with auto_map AutoConfig only and without
#      moe_router_enable_expert_bias (backends/nemo-rl/setup/stage_model.sh adds the modeling code and auto_map),
#      README.md with the source and the job.
#   SRC=<checkpoint root (tracker) or iter_N folder> OUT=<new folder> [AFTER=<job id>] bash shared/sft-checkpoint/export_kda.sh
# The root's iteration is read when the job starts, so AFTER can be the training or EMA job that writes it.
# Do not point OUT directly inside $SCRATCH/models/ if passing OUT as SFT_EXPORT to run.sh (stage_model.sh stages into
# $SCRATCH/models/<basename>); export under e.g. ${SFT_OUT}/exports/<name> instead.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
# shellcheck disable=SC2034
BACKEND_DIR="${ROOT}/backends/megatron-sft"
# shellcheck source=/dev/null
source "${ROOT}/sites/load.sh" && rl_infra_load

: "${SRC:?SRC=<checkpoint root or iter_N folder>}"
: "${OUT:?OUT=<new export folder>}"
SRC="${SRC%/}"
OUT="${OUT%/}"
if [[ -L "${OUT}" ]]; then
    echo "ERROR: ${OUT} is a symlink; pass a new directory path" >&2; exit 1
elif [[ -e "${OUT}" ]]; then
    [[ -d "${OUT}" && -r "${OUT}" && -z "$(ls -A "${OUT}")" ]] \
        || { echo "ERROR: ${OUT} exists and is not an empty directory" >&2; exit 1; }
fi

TOKENIZER_DIR="${TOKENIZER_DIR:-${TOKENIZER_MODEL}}"
[[ -f "${TOKENIZER_DIR}/tokenizer.json" ]] \
    || { echo "ERROR: no tokenizer.json under TOKENIZER_DIR=${TOKENIZER_DIR} (run backends/megatron-sft/setup/setup.sh)" >&2; exit 1; }

HFCONV_KDA_COMMIT="${HFCONV_KDA_COMMIT:-c28ed66}"
HFCONV_KDA_DIR="${HFCONV_KDA_DIR:-${PROJECTS_DIR}/hfconverter-kda-${HFCONV_KDA_COMMIT:0:9}}"
# The exporter's image (built by hfconverter cluster/container/build_container.sbatch), kept on capstor.
HF_EXPORT_IMAGE="${HF_EXPORT_IMAGE:-/capstor/store/cscs/swissai/infra01/users/${USER}/containers/apertus2-hf.sqsh}"

_CLONE_TMP=""
trap '[[ -z "${_CLONE_TMP:-}" ]] || rm -rf "${_CLONE_TMP}"' EXIT
if [[ ! -d "${HFCONV_KDA_DIR}/.git" ]]; then
    mkdir -p "$(dirname "${HFCONV_KDA_DIR}")"
    _CLONE_TMP="$(mktemp -d "${HFCONV_KDA_DIR}.clone.XXXXXX")"
    git clone -q https://github.com/swiss-ai/hfconverter.git "${_CLONE_TMP}"
    git -C "${_CLONE_TMP}" cat-file -e "${HFCONV_KDA_COMMIT}^{commit}" 2>/dev/null \
        || git -C "${_CLONE_TMP}" fetch -q origin "${HFCONV_KDA_COMMIT}"
    git -C "${_CLONE_TMP}" -c advice.detachedHead=false checkout -q "${HFCONV_KDA_COMMIT}"
    if mv -T "${_CLONE_TMP}" "${HFCONV_KDA_DIR}" 2>/dev/null || { [[ ! -e "${HFCONV_KDA_DIR}" ]] && mv "${_CLONE_TMP}" "${HFCONV_KDA_DIR}" 2>/dev/null; }; then
        _CLONE_TMP=""
    else
        rm -rf "${_CLONE_TMP}"; _CLONE_TMP=""
        [[ -d "${HFCONV_KDA_DIR}/.git" ]] || { echo "ERROR: could not move clone into ${HFCONV_KDA_DIR}" >&2; exit 1; }
    fi
fi
target_sha="$(git -C "${HFCONV_KDA_DIR}" rev-parse "${HFCONV_KDA_COMMIT}^{commit}" 2>/dev/null || true)"
if [[ -z "${target_sha}" || "$(git -C "${HFCONV_KDA_DIR}" rev-parse HEAD 2>/dev/null)" != "${target_sha}" ]]; then
    [[ -n "${target_sha}" ]] || git -C "${HFCONV_KDA_DIR}" fetch -q origin
    git -C "${HFCONV_KDA_DIR}" -c advice.detachedHead=false checkout -q "${HFCONV_KDA_COMMIT}"
fi

[[ -f "${HF_EXPORT_IMAGE}" ]] || { echo "ERROR: exporter image ${HF_EXPORT_IMAGE} not found (HF_EXPORT_IMAGE)" >&2; exit 1; }
mkdir -p "${SFT_OUT}/logs" "${SFT_OUT}/configs"

# Content-hashed atomic EDF file so concurrent exports never truncate or mutate a shared hf-export.toml.
hf_env_hash="$(printf '%s\0%s' "${HF_EXPORT_IMAGE}" "${HFCONV_KDA_DIR}" | md5sum | cut -c1-8)"
HF_ENV="${SFT_OUT}/configs/hf-export-${hf_env_hash}.toml"
hf_env_tmp="$(mktemp "${HF_ENV}.XXXXXX")"
cat > "${hf_env_tmp}" <<EOF
image = "${HF_EXPORT_IMAGE}"
mounts = ["/capstor:/capstor", "/users:/users", "/iopsstor:/iopsstor", "/ritom:/ritom"]
workdir = "${HFCONV_KDA_DIR}"
writable = true

[env]
PMIX_MCA_psec = "native"

[annotations]
com.hooks.cxi.enabled = "false"
EOF
mv -f "${hf_env_tmp}" "${HF_ENV}"

REPO="${HFCONV_KDA_DIR}"
VERIFY_LOAD="${VERIFY_LOAD:-0}"
export SRC OUT REPO HF_ENV TOKENIZER_DIR VERIFY_LOAD
sbatch_args=(
    --parsable
    --nodes=1
    --time="${EXPORT_TIME:-01:00:00}"
    --account="${ACCOUNT}"
    --partition="${EXPORT_PARTITION:-${DEFAULT_PARTITION}}"
    --job-name="sft-export-$(basename "${OUT}")"
    --output="${SFT_OUT}/logs/%x-%j.out"
    --export=ALL
)
[[ -z "${AFTER:-}" ]] || sbatch_args+=(--dependency="afterok:${AFTER}")
read -r -a extra <<< "${EXPORT_SBATCH_EXTRA:-}"
(( ${#extra[@]} == 0 )) || sbatch_args+=("${extra[@]}")

job="$(sbatch "${sbatch_args[@]}" "${HERE}/export_kda.sbatch")"
echo "export: job ${job}${AFTER:+ (after ${AFTER})}: ${SRC} -> ${OUT}; log ${SFT_OUT}/logs/sft-export-$(basename "${OUT}")-${job}.out"
