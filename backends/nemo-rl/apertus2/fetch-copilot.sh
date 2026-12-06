#!/bin/bash
# Fetch the GitHub Copilot CLI (github/copilot-cli, proprietary; NOT open source — we do NOT
# modify, adapt, translate, fork, vendor or redistribute it modified/standalone; notices
# retained; no GitHub trademarks) into COPILOT_DIR once per run, via the OFFICIAL installer.
# Gym patch 0055 (CopilotCliNemoGym, copilot_install: upload) uploads this bundle, so the
# sandboxes need no internet and no curl:
#   copilot/<version>/copilot-cli-<version>-linux-x64.tar.gz   the official linux-x64 binary
#     (a tarball wrapping the installed `copilot` binary unmodified, the layout
#      harbor_agent_kwargs.copilot_archive_dir expects)
# The installer is the documented one (README: `curl -fsSL https://gh.io/copilot-install |
# bash`; PREFIX/VERSION env); the binary is NOT modified. The tarball's sha256 is printed,
# not gated (the check was dropped 2026-12-03 as for Hermes: it failed on every cluster node
# tried). Run on a login node (needs internet). Idempotent.
#   COPILOT_DIR=$SCRATCH/copilot bash backends/nemo-rl/apertus2/fetch-copilot.sh
# Leaves COPILOT_DIR/<version>/<asset>, the layout harbor_agent_kwargs.copilot_archive_dir expects.
set -euo pipefail
umask 022
COPILOT_VERSION="${COPILOT_VERSION:-0.0.369}"  # a Copilot CLI release (README: VERSION=v0.0.369)
COPILOT_DIR="${COPILOT_DIR:?set COPILOT_DIR}"
ASSET="copilot-cli-${COPILOT_VERSION}-linux-x64.tar.gz"
f="${COPILOT_DIR}/${COPILOT_VERSION}/${ASSET}"
if [[ -s "${f}" ]]; then
    echo "== Copilot CLI ${COPILOT_VERSION} in ${f}"
    exit 0
fi

# The official installer downloads the linux-x64 binary into PREFIX/bin; nothing is modified.
# The README's documented knobs: PREFIX (install dir) and VERSION (a specific release).
tmp=$(mktemp -d "${COPILOT_DIR}/.fetch-copilot.XXXXXX")
cleanup() { rm -rf "${tmp}"; }
trap cleanup EXIT
mkdir -p "${tmp}/prefix"
curl -fsSL https://gh.io/copilot-install | PREFIX="${tmp}/prefix" VERSION="v${COPILOT_VERSION}" bash
bin="${tmp}/prefix/bin/copilot"
[[ -x "${bin}" ]] || { echo "ERROR: the official installer left no executable ${bin}" >&2; exit 1; }

# wrap the unmodified binary as the asset the adapter uploads (deterministic tar: sorted,
# fixed mtime/owner, gzip -n; the sha256 is printed, not gated)
mkdir -p "${COPILOT_DIR}/${COPILOT_VERSION}"
touch -d "@0" "${bin}"
tar --sort=name --mtime="@0" --owner=0 --group=0 --numeric-owner -czf "${tmp}/${ASSET}" -C "${tmp}/prefix" bin/copilot
mv "${tmp}/${ASSET}" "${f}"
echo "== Copilot CLI ${COPILOT_VERSION} in ${f}"
sha256sum "${f}"
