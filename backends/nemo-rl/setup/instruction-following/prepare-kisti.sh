#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../job/instruction-following/kisti-env.sh"
PREPARER="${IFGYM_KISTI_INFRA}/backends/nemo-rl/setup/instruction-following/prepare_checkout.sh"
PIN_FILE="${IFGYM_KISTI_INFRA}/backends/nemo-rl/env/pin"
BACKEND_DIR="${IFGYM_KISTI_INFRA}/backends/nemo-rl"
MODEL="${1:-chonk}"
MODE="${2:-}"
if [[ "${MODEL}" == --dry-run ]]; then MODE=--dry-run; MODEL=chonk; fi
[[ "$#" -le 2 && ( "${MODEL}" == chonk || "${MODEL}" == apertus8b ) && ( -z "${MODE}" || "${MODE}" == --dry-run ) ]] || {
  echo "Usage: $0 [chonk|apertus8b] [--dry-run]" >&2; exit 2;
}

if [[ "${MODEL}" == chonk ]]; then
  destination="${KISTI_CHONK_CHECKOUT:-${KISTI_SCRATCH}/ifgym-nemo-rl-chonk-rollouts/nemo-rl}"
else
  destination="${KISTI_8B_CHECKOUT:-${KISTI_SCRATCH}/ifgym-nemo-rl-8b-rollouts/nemo-rl}"
fi
patch_files=("${IFGYM_KISTI_INFRA}"/backends/nemo-rl/patches/ray-sub/*.patch "${BACKEND_DIR}"/patches/nemo-rl/*.patch)
patch_inputs=("${PIN_FILE}")
for path in "${patch_files[@]}"; do
  [[ -f "${path}" ]] && patch_inputs+=("${path}")
done
expected_stack="$(cat "${patch_inputs[@]}" | sha256sum | awk '{print $1}')"
if [[ -e "${destination}" || -L "${destination}" ]]; then
  if [[ -d "${destination}/.git" && "$(cat "${destination}/.ifgym-patch-stack" 2>/dev/null || true)" == "${expected_stack}" ]]; then
    echo "== prepared checkout already valid: ${destination}"
  else
    echo "ERROR: destination exists but is not a valid prepared IFGym checkout: ${destination}" >&2
    echo "       Existing files were left untouched; choose another KISTI_*_CHECKOUT path." >&2
    exit 1
  fi
elif [[ "${MODE}" == --dry-run ]]; then
  printf 'Would run: PROJECTS_DIR=%q NEMO_RL_DIR=%q bash %q %q\n' \
    "${KISTI_PROJECTS_DIR}" "${destination}" "${PREPARER}" "${destination}"
else
  PROJECTS_DIR="${KISTI_PROJECTS_DIR}" NEMO_RL_DIR="${destination}" \
    bash "${PREPARER}" "${destination}"
fi

if [[ "${MODEL}" == chonk ]]; then
  if [[ "${MODE}" == --dry-run ]]; then
    "${SCRIPT_DIR}/stage_chonk-kisti.sh" --dry-run
  else
    "${SCRIPT_DIR}/stage_chonk-kisti.sh"
  fi
fi
