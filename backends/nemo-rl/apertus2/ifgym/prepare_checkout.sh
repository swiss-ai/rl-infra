#!/usr/bin/env bash
# Recreate the pinned NeMo-RL checkout used by IFGym, without creating commits.
# Usage:
#   NEMO_RL_DIR=/path/to/checkout bash prepare_checkout.sh
#   bash prepare_checkout.sh /path/to/checkout
# The destination must not already exist. PR changes and local patches are left staged.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APERTUS2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT="$(cd "${APERTUS2_DIR}/../../.." && pwd)"
PIN_FILE="${APERTUS2_DIR}/pin"
# shellcheck disable=SC1090
source "${PIN_FILE}"

if [[ "$#" -gt 1 ]]; then
    echo "Usage: $0 [checkout-directory]" >&2
    exit 2
fi
DESTINATION="${1:-${NEMO_RL_DIR:-${PROJECTS_DIR:-${HOME}/projects}/nemo-rl-apertus2}}"
if [[ -e "${DESTINATION}" || -L "${DESTINATION}" ]]; then
    echo "ERROR: destination already exists: ${DESTINATION}" >&2
    echo "       Choose a new path; this script never modifies an existing checkout." >&2
    exit 1
fi

mkdir -p "$(dirname "${DESTINATION}")"
echo "== cloning ${NEMO_RL_URL} into ${DESTINATION}"
git clone --filter=blob:none "${NEMO_RL_URL}" "${DESTINATION}"
git -C "${DESTINATION}" checkout --detach "${NEMO_RL_COMMIT}"

resolve_pr_2517_conflicts() {
    local path="$1" base ours theirs tmp
    case "${path}" in
        nemo_rl/models/generation/vllm/vllm_worker.py)
            base="$(mktemp)"; ours="$(mktemp)"; theirs="$(mktemp)"; tmp="$(mktemp)"
            git -C "${DESTINATION}" show ":1:${path}" > "${base}"
            git -C "${DESTINATION}" show ":2:${path}" > "${ours}"
            git -C "${DESTINATION}" show ":3:${path}" > "${theirs}"
            # Match merge -Xtheirs: choose PR 2517 only for conflicting hunks.
            git merge-file --theirs -p "${ours}" "${base}" "${theirs}" > "${tmp}"
            cat "${tmp}" > "${DESTINATION}/${path}"
            rm -f "${base}" "${ours}" "${theirs}" "${tmp}"
            git -C "${DESTINATION}" add -- "${path}"
            ;;
        tests/unit/test_recipes_and_test_suites.py)
            # The pinned setup intentionally keeps this file exactly as it was at the fork pin.
            git -C "${DESTINATION}" restore --source=HEAD --staged --worktree -- "${path}"
            ;;
        *)
            echo "ERROR: unexpected PR #2517 conflict: ${path}" >&2
            return 1
            ;;
    esac
}

while read -r repo pr sha; do
    [[ -n "${repo:-}" ]] || continue
    pr_url="https://github.com/${repo}.git"
    echo "== fetching ${repo} PR #${pr} at ${sha}"
    git -C "${DESTINATION}" fetch --no-tags "${pr_url}" "pull/${pr}/head"
    if ! git -C "${DESTINATION}" cat-file -e "${sha}^{commit}" 2>/dev/null; then
        git -C "${DESTINATION}" fetch --no-tags "${pr_url}" "${sha}"
    fi
    git -C "${DESTINATION}" cat-file -e "${sha}^{commit}"

    base="$(git -C "${DESTINATION}" merge-base HEAD "${sha}")"
    if git -C "${DESTINATION}" diff --binary --full-index "${base}" "${sha}" \
        | git -C "${DESTINATION}" apply --3way --index -; then
        :
    elif [[ "${repo}" == NVIDIA-NeMo/RL && "${pr}" == 2517 ]]; then
        mapfile -t conflicts < <(git -C "${DESTINATION}" diff --name-only --diff-filter=U)
        if [[ "${#conflicts[@]}" -ne 2 ]]; then
            echo "ERROR: PR #2517 produced ${#conflicts[@]} conflicts; expected its two known files." >&2
            exit 1
        fi
        for path in "${conflicts[@]}"; do
            resolve_pr_2517_conflicts "${path}"
        done
        if [[ -n "$(git -C "${DESTINATION}" diff --name-only --diff-filter=U)" ]]; then
            echo "ERROR: unresolved conflicts remain after PR #2517 resolution." >&2
            exit 1
        fi
    else
        echo "ERROR: PR ${repo}#${pr} could not be applied cleanly." >&2
        exit 1
    fi
done <<< "${NEMO_RL_PRS}"

for patch_file in \
    "${ROOT}"/backends/nemo-rl/patches/*.patch \
    "${APERTUS2_DIR}"/patches/nemo-rl/*.patch; do
    [[ -f "${patch_file}" ]] || continue
    echo "== applying $(basename "${patch_file}")"
    git -C "${DESTINATION}" apply --3way --index "${patch_file}"
done

# Record the exact inputs so setup can reject a stale prepared checkout.
cat "${PIN_FILE}" "${ROOT}"/backends/nemo-rl/patches/*.patch \
    "${APERTUS2_DIR}"/patches/nemo-rl/*.patch | sha256sum | awk '{print $1}' \
    > "${DESTINATION}/.ifgym-patch-stack"

# Prevent an accidental push of this locally assembled working tree.
git -C "${DESTINATION}" remote set-url --push origin no_push
echo "== prepared ${DESTINATION}"
echo "   HEAD remains ${NEMO_RL_COMMIT}; PR changes and patches are staged, with no commits created."
