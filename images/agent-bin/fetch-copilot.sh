#!/bin/bash
# Fetch the GitHub Copilot CLI (github/copilot-cli) x86_64 build into COPILOT_DIR once per run.
#
# GitHub Copilot CLI (github/copilot-cli) is a SEPARATE PROPRIETARY product, NOT open source: we
# do NOT modify, adapt, translate, fork, vendor or redistribute it (modified or standalone); we
# retain its notices; no GitHub trademarks are used. Copilot SERVICE terms are separate +
# plan-specific; NOTHING here is a legal opinion. The x86_64 build is downloaded UNMODIFIED from
# the official GitHub releases (the asset + its pinned sha256), exactly as the official
# installer would deliver it for a linux-x64 host.
#
# WHY A DIRECT DOWNLOAD (not the installer): the cluster's login nodes are aarch64, so running
# the official installer here installs the aarch64 binary (run 5547714: an ARM aarch64 ELF
# cannot exec in the x86_64 task sandboxes on Breithorn — the shell falls back to script
# interpretation, "Syntax error: word unexpected"). The task sandboxes are x86_64, so we fetch
# the linux-x64 release asset directly and pin its sha256.
#
# Gym patch 0055 (CopilotCliNemoGym, copilot_install: upload) uploads this bundle, so the
# sandboxes need no internet and no curl.
#
# Env: COPILOT_VERSION (default 1.0.121; the pinned upstream release with the x86_64 asset),
#      COPILOT_DIR (default $SCRATCH/copilot; run-agent-v.sh runs this into it).
set -euo pipefail
umask 022
COPILOT_VERSION="${COPILOT_VERSION:-1.0.121}"
COPILOT_DIR="${COPILOT_DIR:?set COPILOT_DIR}"
ASSET="copilot-cli-${COPILOT_VERSION}-linux-x64.tar.gz"
f="${COPILOT_DIR}/${COPILOT_VERSION}/${ASSET}"
if [[ -s "${f}" ]]; then
    echo "== Copilot CLI ${COPILOT_VERSION} in ${f}"
    exit 0
fi

# The x86_64 build: downloaded directly from the official GitHub releases (see the header).
# v1.0.121 (2026-12-04): copilot-linux-x64.tar.gz, 175402513 bytes.
UPSTREAM_URL="https://github.com/github/copilot-cli/releases/download/v${COPILOT_VERSION}/copilot-linux-x64.tar.gz"
UPSTREAM_SHA256="27a269d41bd5436a1cca1f8763cedc957c52e5cf185999374a9f679114a0f267"

tmp=$(mktemp -d "${COPILOT_DIR}/.fetch-copilot.XXXXXX")
cleanup() { rm -rf "${tmp}"; }
trap cleanup EXIT
mkdir -p "${tmp}/prefix/bin" "${tmp}/extract"
curl -fsSL -o "${tmp}/upstream.tar.gz" "${UPSTREAM_URL}"
echo "${UPSTREAM_SHA256}  ${tmp}/upstream.tar.gz" | sha256sum -c --quiet

# Normalize the layout: whatever the upstream tarball contains, find the copilot executable (a
# single self-contained binary) and put it at prefix/bin/copilot, the layout harbor_agent_kwargs
# .copilot_archive_dir expects and the install template unpacks.
tar -xzf "${tmp}/upstream.tar.gz" -C "${tmp}/extract"
bin="$(find "${tmp}/extract" -type f -name copilot | head -n 1)"
[[ -n "${bin}" && -x "${bin}" ]] || { echo "ERROR: no executable copilot in the upstream tarball" >&2; exit 1; }
cp "${bin}" "${tmp}/prefix/bin/copilot"

# deterministic asset (sorted, fixed mtime/owner, gzip -n); the sha256 is printed, not gated
mkdir -p "${COPILOT_DIR}/${COPILOT_VERSION}"
touch -d "@0" "${tmp}/prefix/bin/copilot"
tar --sort=name --mtime="@0" --owner=0 --group=0 --numeric-owner -czf "${tmp}/${ASSET}" -C "${tmp}/prefix" bin/copilot
mv "${tmp}/${ASSET}" "${f}"
echo "== Copilot CLI ${COPILOT_VERSION} in ${f}"
sha256sum "${f}"
