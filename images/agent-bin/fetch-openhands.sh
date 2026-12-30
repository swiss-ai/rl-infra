#!/bin/bash
# Build a self-contained x86_64 OpenHands SDK bundle (python-build-standalone 3.12 + openhands-sdk +
# openhands-tools coding dependencies) into OPENHANDS_DIR once per run. Run on a login node (needs
# internet and uv); idempotent. Gym patch 0053 (openhands_install: upload) uploads this archive into
# every sandbox, so air-gapped sandboxes need no internet, no system Python 3.12, and no uv/curl.
#   OPENHANDS_DIR=$SCRATCH/openhands bash backends/nemo-rl/apertus2/fetch-openhands.sh
# Leaves OPENHANDS_DIR/<version>/openhands-sdk-linux-x86_64.tar.gz, the layout
# harbor_agent_kwargs.openhands_archive_dir expects.
set -euo pipefail

OPENHANDS_VERSION="${OPENHANDS_VERSION:-1.66.0}"
OPENHANDS_DIR="${OPENHANDS_DIR:?set OPENHANDS_DIR}"
ASSET="openhands-sdk-linux-x86_64.tar.gz"

# Pinned astral-sh/python-build-standalone 3.12 x86_64 (glibc >= 2.17 compatible).
PY_TAG="20261201"
PY_ASSET="cpython-3.12.16+${PY_TAG}-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
PY_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PY_TAG}/${PY_ASSET/+/%2B}"
PY_SHA256="9c494efad4224aa6f6ed2e0083ff26abd2a743c6698451fd99758974b453a617"

UV="${UV:-$(command -v uv 2>/dev/null || echo "${HOME}/.local/bin/uv")}"
[[ -x "${UV}" ]] || { echo "ERROR: uv not found (needed to cross-install x86_64 wheels)" >&2; exit 1; }

out="${OPENHANDS_DIR}/${OPENHANDS_VERSION}/${ASSET}"
stamp="${out}.stamp"
expected_stamp="openhands=${OPENHANDS_VERSION} py=${PY_ASSET} sha256=${PY_SHA256}"

if [[ -s "${out}" ]] && [[ -f "${stamp}" ]] && [[ "$(cat "${stamp}")" == "${expected_stamp}" ]]; then
    echo "== OpenHands SDK ${OPENHANDS_VERSION} bundle in ${out}"
    exit 0
fi

mkdir -p "$(dirname "${out}")"
py_cache="${OPENHANDS_DIR}/cache/${PY_ASSET}"
mkdir -p "$(dirname "${py_cache}")"

if [[ ! -s "${py_cache}" ]] || ! echo "${PY_SHA256}  ${py_cache}" | sha256sum -c --quiet - 2>/dev/null; then
    py_tmp="${py_cache}.part.$$"
    trap 'rm -f "${py_tmp}"' EXIT
    echo "== Fetching ${PY_ASSET}"
    curl -fsSL --retry 3 -o "${py_tmp}" "${PY_URL}"
    echo "${PY_SHA256}  ${py_tmp}" | sha256sum -c --quiet - \
        || { echo "ERROR: ${PY_ASSET} checksum mismatch" >&2; exit 1; }
    mv -f "${py_tmp}" "${py_cache}"
    trap - EXIT
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/fetch-openhands.XXXXXX")"
tmp_out="${out}.part.$$"
trap 'rm -rf "${work}" "${tmp_out}"' EXIT

echo "== Extracting standalone Python 3.12 (x86_64)"
tar -xzf "${py_cache}" -C "${work}"
[[ -x "${work}/python/bin/python3" ]] || { echo "ERROR: python/bin/python3 missing in ${PY_ASSET}" >&2; exit 1; }

echo "== Cross-installing openhands-sdk==${OPENHANDS_VERSION} + coding tools for x86_64"
# Install openhands-sdk plus openhands-tools runtime deps excluding browser-use/playwright/tom-swe
# (Harbor coding runner only imports TerminalTool, FileEditorTool, and TaskTrackerTool).
"${UV}" pip install --quiet \
    --target "${work}/site-packages" \
    --python-platform x86_64-unknown-linux-gnu \
    --python-version 3.12 \
    "openhands-sdk==${OPENHANDS_VERSION}" \
    "tree-sitter>=0.26.1" \
    "tree-sitter-bash>=0.23" \
    "binaryornot>=0.6.0" \
    "cachetools" \
    "filelock>=4.3.1" \
    "libtmux>=0.68.0" \
    "psutil>=7.2.2" \
    "func-timeout>=4.3.5" \
    "certifi>=2026.10.19"

"${UV}" pip install --quiet \
    --target "${work}/site-packages" \
    --python-platform x86_64-unknown-linux-gnu \
    --python-version 3.12 \
    --no-deps \
    "openhands-tools==${OPENHANDS_VERSION}"

# Verify no non-x86_64 shared libraries slipped in when building on an ARM64 login node.
bad_so="$(find "${work}/site-packages" -name "*.so*" -exec file {} + | grep -v "x86-64" || true)"
if [[ -n "${bad_so}" ]]; then
    echo "ERROR: non-x86_64 shared libraries in bundle:" >&2
    echo "${bad_so}" >&2
    exit 1
fi

echo "== Packing ${out}"
tar -czf "${tmp_out}" -C "${work}" python site-packages
mv -f "${tmp_out}" "${out}"
printf "%s\n" "${expected_stamp}" > "${stamp}"
echo "== OpenHands SDK ${OPENHANDS_VERSION} bundle ready at ${out} ($(du -h "${out}" | cut -f1))"
