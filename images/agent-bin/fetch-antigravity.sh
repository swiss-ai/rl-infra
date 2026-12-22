#!/bin/bash
# Fetch the Antigravity CLI release archive (Google's agy; PROPRIETARY, the Google Antigravity Additional Terms of
# Service) into ANTIGRAVITY_DIR, checked against the sha256 pinned here. Run on a login node (needs internet);
# idempotent. For run AG's upload mode (ANTIGRAVITY_INSTALL=upload: Gym patch 0065's antigravity_install: upload
# uploads it into every sandbox, ~113 MB per sandbox), until the agent-image-volumes image is mounted.
#   ANTIGRAVITY_DIR=$SCRATCH/antigravity bash backends/nemo-rl/apertus2/fetch-antigravity.sh
# Leaves ANTIGRAVITY_DIR/<version>/cli_linux_x64_musl.tar.gz, the layout antigravity_archive_dir expects.
# The asset is the static musl x86_64 build that antigravity.google/cli/install.sh installs (its manifest
# https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests/linux_amd64_musl.json names it and
# gives its sha512); the URL carries a build id, so a new version needs its URL and sha256 here (and in the
# agent-image-volumes build.sh and the Gym adapter's KNOWN_ARCHIVE_SHA256).
set -euo pipefail
ANTIGRAVITY_VERSION="${ANTIGRAVITY_VERSION:-1.5.30}"
ANTIGRAVITY_DIR="${ANTIGRAVITY_DIR:?set ANTIGRAVITY_DIR}"
ASSET=cli_linux_x64_musl.tar.gz
declare -A URL=(
    [1.5.30]=https://storage.googleapis.com/antigravity-public/antigravity-cli/1.5.30-6546581994995712/linux-x64-musl/cli_linux_x64_musl.tar.gz
)
declare -A SHA256=(  # the same pin as the Gym adapter (manifest sha512 a0e4dca2...62ba6c)
    [1.5.30]=eca91a9cd264a0749316ae3319b5e3d7f080b34d37a1121346f7e9dcabc67578
)
url="${URL[${ANTIGRAVITY_VERSION}]:-}" sum="${SHA256[${ANTIGRAVITY_VERSION}]:-}"
[[ -n "${url}" && -n "${sum}" ]] || { echo "ERROR: no pinned URL/sha256 for Antigravity CLI ${ANTIGRAVITY_VERSION}; add them here" >&2; exit 1; }
f="${ANTIGRAVITY_DIR}/${ANTIGRAVITY_VERSION}/${ASSET}"
if [[ -s "${f}" ]] && echo "${sum}  ${f}" | sha256sum -c --quiet - 2>/dev/null; then
    echo "== Antigravity CLI ${ANTIGRAVITY_VERSION} in ${f}"
    exit 0
fi
mkdir -p "$(dirname "${f}")"
tmp="${f}.part.$$"
trap 'rm -f "${tmp}"' EXIT
curl -fsSL --retry 3 -o "${tmp}" "${url}"
echo "${sum}  ${tmp}" | sha256sum -c --quiet - || { echo "ERROR: Antigravity CLI ${ANTIGRAVITY_VERSION} checksum mismatch" >&2; exit 1; }
# a rename, never an overwrite in place: running jobs that read the old file keep reading it
mv -f "${tmp}" "${f}"
echo "== Antigravity CLI ${ANTIGRAVITY_VERSION} fetched to ${f}"
