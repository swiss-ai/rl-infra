#!/bin/bash
# Fetch the Codex CLI release archive (github.com/openai/codex, Apache-2.0) into CODEX_DIR once per
# run, checked against the release's published sha256 (pinned here). Run on a login node (needs
# internet); idempotent. Gym patch 0050 (codex_install: upload) uploads it from there into every
# sandbox, so sandboxes need no internet and no python3/curl/wget/Node.
#   CODEX_DIR=$SCRATCH/codex bash backends/nemo-rl/apertus2/fetch-codex.sh
# Leaves CODEX_DIR/<version>/<asset>, the layout harbor_agent_kwargs.codex_archive_dir expects.
set -euo pipefail
CODEX_VERSION="${CODEX_VERSION:-0.174.0}"
CODEX_DIR="${CODEX_DIR:?set CODEX_DIR}"
# Static musl x86_64 Rust binary (works on any Linux x86_64 image regardless of glibc/musl).
ASSET=codex-x86_64-unknown-linux-musl.tar.gz
declare -A SHA256=(  # "digest" of the asset in the GitHub release API; the same pin as the Gym adapter
    [0.174.0]=f724403204e9c42ce4d4f7d4a3de15b1d7aadb267cd0dd86e1f8d6e6da54aca1
)
sum="${SHA256[${CODEX_VERSION}]:-}"
[[ -n "${sum}" ]] || { echo "ERROR: no pinned sha256 for Codex ${CODEX_VERSION}; add it here" >&2; exit 1; }
f="${CODEX_DIR}/${CODEX_VERSION}/${ASSET}"
if [[ -s "${f}" ]] && echo "${sum}  ${f}" | sha256sum -c --quiet - 2>/dev/null; then
    echo "== Codex ${CODEX_VERSION} in ${f}"
    exit 0
fi
mkdir -p "$(dirname "${f}")"
tmp="${f}.part.$$"
trap 'rm -f "${tmp}"' EXIT
curl -fsSL --retry 3 -o "${tmp}" \
    "https://github.com/openai/codex/releases/download/rust-v${CODEX_VERSION}/${ASSET}"
echo "${sum}  ${tmp}" | sha256sum -c --quiet - || { echo "ERROR: Codex ${CODEX_VERSION} checksum mismatch" >&2; exit 1; }
# a rename, never an overwrite in place: running jobs that read the old file keep reading it
mv -f "${tmp}" "${f}"
echo "== Codex ${CODEX_VERSION} fetched to ${f}"
