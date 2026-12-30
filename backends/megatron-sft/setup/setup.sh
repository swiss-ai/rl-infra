#!/bin/bash
# Fetch pinned Megatron-LM-MoE and tokenizer checkouts as atomic blobless clones.
# Invoked by launch.sh; safe to rerun.
set -euo pipefail

# --- Load site paths and clean up incomplete clones ---
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$(cd "${HERE}/.." && pwd)"
ROOT="$(cd "${BACKEND_DIR}/../.." && pwd)"
# shellcheck source=/dev/null
source "${ROOT}/sites/load.sh" && rl_infra_load

_CLONE_TMP=""
trap '[[ -z "${_CLONE_TMP:-}" ]] || rm -rf "${_CLONE_TMP}"' EXIT

# --- Create or update one checkout at its pinned commit ---
clone_at() {  # <url> <dir> <commit>
    local url="$1" dir="$2" commit="$3" target=""
    if [[ ! -d "${dir}/.git" ]]; then
        mkdir -p "$(dirname "${dir}")"
        _CLONE_TMP="$(mktemp -d "${dir}.clone.XXXXXX")"
        git clone -q --filter=blob:none --no-checkout "${url}" "${_CLONE_TMP}"
        git -C "${_CLONE_TMP}" cat-file -e "${commit}^{commit}" 2>/dev/null \
            || git -C "${_CLONE_TMP}" fetch -q origin "${commit}"
        git -C "${_CLONE_TMP}" -c advice.detachedHead=false checkout -q "${commit}"
        if mv -T "${_CLONE_TMP}" "${dir}" 2>/dev/null || { [[ ! -e "${dir}" ]] && mv "${_CLONE_TMP}" "${dir}" 2>/dev/null; }; then
            _CLONE_TMP=""
        else
            rm -rf "${_CLONE_TMP}"
            _CLONE_TMP=""
            [[ -d "${dir}/.git" ]] || { echo "ERROR: could not move clone into ${dir}" >&2; return 1; }
        fi
    fi
    target="$(git -C "${dir}" rev-parse "${commit}^{commit}" 2>/dev/null || true)"
    if [[ -z "${target}" || "$(git -C "${dir}" rev-parse HEAD 2>/dev/null)" != "${target}" ]]; then
        [[ -n "${target}" ]] || git -C "${dir}" fetch -q origin "${commit}"
        git -C "${dir}" -c advice.detachedHead=false checkout -q "${commit}"
    fi
    echo "${dir} @ $(git -C "${dir}" rev-parse --short HEAD)"
}

# --- Prepare the trainer and tokenizer checkouts ---
clone_at "${MEGATRON_SFT_URL}" "${MEGATRON_SFT_DIR}" "${MEGATRON_SFT_COMMIT}"
clone_at "${TOKENIZER_URL}" "${TOKENIZER_DIR}" "${TOKENIZER_COMMIT}"
[[ -f "${MEGATRON_SFT_DIR}/megatron/training/datasets/apertus_sft_dataset.py" ]] \
    || { echo "ERROR: ${MEGATRON_SFT_DIR} has no Apertus SFT trainer (megatron/training/datasets/apertus_sft_dataset.py)" >&2; exit 1; }
[[ -f "${TOKENIZER_MODEL}/tokenizer.json" ]] || { echo "ERROR: no tokenizer.json under ${TOKENIZER_MODEL}" >&2; exit 1; }
