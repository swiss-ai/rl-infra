#!/bin/bash
# Bring the Megatron SFT sources up to date: the trainer (Megatron-LM-MoE at MEGATRON_SFT_COMMIT) and the tokenizer
# (apertus-omni-tokenizer at TOKENIZER_COMMIT), each a blobless clone at one commit. Run by launch.sh; safe to rerun.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$(cd "${HERE}/.." && pwd)"
ROOT="$(cd "${BACKEND_DIR}/../.." && pwd)"
source "${ROOT}/sites/load.sh" && rl_infra_load

clone_at() {  # <url> <dir> <commit>
    local url="$1" dir="$2" commit="$3"
    [[ -d "${dir}/.git" ]] || git clone -q --filter=blob:none --no-checkout "${url}" "${dir}"
    if [[ "$(git -C "${dir}" rev-parse HEAD 2>/dev/null)" != "${commit}" ]]; then
        git -C "${dir}" cat-file -e "${commit}^{commit}" 2>/dev/null || git -C "${dir}" fetch -q origin "${commit}"
        git -C "${dir}" -c advice.detachedHead=false checkout -q "${commit}"
    fi
    echo "${dir} @ $(git -C "${dir}" rev-parse --short HEAD)"
}
clone_at "${MEGATRON_SFT_URL}" "${MEGATRON_SFT_DIR}" "${MEGATRON_SFT_COMMIT}"
clone_at "${TOKENIZER_URL}" "${TOKENIZER_DIR}" "${TOKENIZER_COMMIT}"
[[ -f "${MEGATRON_SFT_DIR}/megatron/training/datasets/apertus_sft_dataset.py" ]] \
    || { echo "ERROR: ${MEGATRON_SFT_DIR} has no Apertus SFT trainer (megatron/training/datasets/apertus_sft_dataset.py)" >&2; exit 1; }
[[ -f "${TOKENIZER_MODEL}/tokenizer.json" ]] || { echo "ERROR: no tokenizer.json under ${TOKENIZER_MODEL}" >&2; exit 1; }
