#!/bin/bash
# Build the agent-binary images (chisel, OpenCode, pi) for Kubernetes image volumes, test each one mounted
# read-only into a container, and write one OCI archive per image. Pushes only when PUSH_TO is set.
#   WORK=<build dir> bash images/agent-bin/build.sh [chisel] [opencode] [pi]      (default: all three)
# Env: WORK (required: download cache, build contexts, archives; not /tmp on a tmpfs machine),
#      CHISEL_VERSION / OPENCODE_VERSION / PI_VERSION (default: the pinned ones below),
#      IMAGE_PREFIX (local names, default localhost/agent-bin -> localhost/agent-bin/<name>:<version>),
#      TEST_IMAGE (glibc image with sh and sha256sum, default docker.io/library/debian:bookworm-slim; SKIP_TEST=1),
#      PUSH_TO (e.g. <registry>/<project>: skopeo copy every archive to $PUSH_TO/<name>:<version>; needs a login).
# Inputs are the upstream release assets, checked against the sha256 pinned here (the "digest" of the asset in
# the GitHub release API), and the upstream licence from the same tag. All three are MIT, linux/amd64.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:?set WORK to a build directory}"
IMAGE_PREFIX="${IMAGE_PREFIX:-localhost/agent-bin}"
TEST_IMAGE="${TEST_IMAGE:-docker.io/library/debian:bookworm-slim}"
CHISEL_VERSION="${CHISEL_VERSION:-1.12.0}"
OPENCODE_VERSION="${OPENCODE_VERSION:-1.17.11}"
PI_VERSION="${PI_VERSION:-1.5.2}"
HERMES_VERSION="${HERMES_VERSION:-0.23.6}"
COPILOT_VERSION="${COPILOT_VERSION:-1.0.121}"
OPENHANDS_VERSION="${OPENHANDS_VERSION:-1.66.0}"
ANTIGRAVITY_VERSION="${ANTIGRAVITY_VERSION:-1.5.30}"
CLAUDE_CODE_VERSION="${CLAUDE_CODE_VERSION:-2.1.326}"

# name:version -> sha256 of the release asset; add a line per new version.
# hermes, openhands: no pin -- the bundle's sha256 varies across build hosts (fetch-hermes.sh /
# fetch-openhands.sh print it, not gate it)
declare -A SHA256=(
    [chisel:1.12.0]=f3f180f1d93aa72cce4e6386f98cc06569a0146fbd65eb4423cf83e6434bcfe6     # chisel_1.12.0_linux_amd64.gz
    [opencode:1.17.11]=36064327d5a3fba662264f5726f517eafa26d1aefb0d59bc95e66bddccf3497b  # opencode-linux-x64-baseline.tar.gz
    [pi:1.5.2]=811c6f2c9e7aaee252b5404252e556fb713aa209c1f7f924226aa77d4ef70cb5          # pi-linux-x64.tar.gz
    [copilot:1.0.121]=27a269d41bd5436a1cca1f8763cedc957c52e5cf185999374a9f679114a0f267  # copilot-linux-x64.tar.gz (v1.0.121)
    [codex:0.174.0]=f724403204e9c42ce4d4f7d4a3de15b1d7aadb267cd0dd86e1f8d6e6da54aca1     # codex-x86_64-unknown-linux-musl.tar.gz (rust-v0.174.0)
    [antigravity:1.5.30]=eca91a9cd264a0749316ae3319b5e3d7f080b34d37a1121346f7e9dcabc67578  # cli_linux_x64_musl.tar.gz
    [claude-code:2.1.326]=b6b3647d981130dc44fc670846ae97b6cde531ffb667cf9c4d17cfcafb38cb37  # linux-x64/claude (manifest.json checksum)
)

# name:version -> URL, for an asset that is not a GitHub release asset (antigravity: from the release manifest)
declare -A ASSET_URLS=(
    [antigravity:1.5.30]=https://storage.googleapis.com/antigravity-public/antigravity-cli/1.5.30-6546581994995712/linux-x64-musl/cli_linux_x64_musl.tar.gz
)

# per binary: version, repo, release asset, how to unpack it, licence path, the command the test runs
# (relative to /<mount>/<version>; HOME=/tmp because the mount is read-only)
spec() {
    # the optional settings below, unset so they do not leak into the next binary
    unset RELEASE_TAG LOCAL_ASSET MOUNT ASSET_URL NOTICE
    case "$1" in
        chisel)   VERSION="${CHISEL_VERSION}"; REPO=jpillora/chisel
                  ASSET="chisel_${VERSION}_linux_amd64.gz"; UNPACK=gunzip; BIN=chisel
                  LICENSE_FILE=LICENSE; LICENSE_GREP='MIT License'; LICENSES=MIT
                  CHECK="./chisel --version" ;;
        # glibc x86_64 without AVX2 (the Breithorn sandboxes are amd64)
        opencode) VERSION="${OPENCODE_VERSION}"; REPO=anomalyco/opencode
                  ASSET=opencode-linux-x64-baseline.tar.gz; UNPACK=tar; BIN=opencode
                  LICENSE_FILE=LICENSE; LICENSE_GREP='MIT License'; LICENSES=MIT
                  CHECK="HOME=/tmp ./opencode --version" ;;
        # glibc x86_64, bun-linux-x64-baseline; the binary needs the files next to it (themes, wasm, docs)
        pi)       VERSION="${PI_VERSION}"; REPO=earendil-works/pi
                  ASSET=pi-linux-x64.tar.gz; UNPACK=tar; BIN=pi/pi
                  LICENSE_FILE=LICENSE; LICENSE_GREP='MIT License'; LICENSES=MIT
                  CHECK="HOME=/tmp ./pi/pi --version" ;;
        # MIT; no self-contained upstream release: the image carries our reproducible bundle
        # (fetch-hermes.sh: CPython 3.14 + Hermes's locked deps + the source tree + ripgrep + bin/hermes);
        # the bundle's sha256 varies across build hosts (fetch-hermes.sh prints it, not gates it), so no pin here
        hermes)  VERSION="${HERMES_VERSION}"; REPO=NousResearch/hermes-agent
                 ASSET="hermes-agent-${HERMES_VERSION}-linux-x64.tar.gz"; UNPACK=tarstrip; BIN=bin/hermes
                 LOCAL_ASSET="${HERMES_BUNDLE:?set HERMES_BUNDLE to the fetch-hermes.sh bundle tarball}"
                 LICENSE_FILE=LICENSE; LICENSE_GREP='MIT License'; LICENSES=MIT
                 CHECK="HOME=/tmp ./bin/hermes --version" ;;
        # PROPRIETARY (the GitHub Copilot CLI License, LICENSE.md in the repo): the x86_64 release asset,
        # unmodified; linux/amd64 like the others (never run the installer on an aarch64 host)
        copilot) VERSION="${COPILOT_VERSION}"; REPO=github/copilot-cli
                 ASSET=copilot-linux-x64.tar.gz; UNPACK=find; BIN=copilot
                 LICENSE_FILE=LICENSE.md; LICENSE_GREP='GitHub Copilot CLI License'
                 LICENSES='GitHub Copilot CLI License (proprietary)'
                 CHECK="HOME=/tmp ./copilot --version" ;;
        # Apache-2.0 (openai/codex): the x86_64 release asset -- a static musl Rust binary (no Node/npm);
        # the release tag is rust-v<version>, not v<version> (the URL prefix differs from the others)
        codex)   VERSION="${CODEX_VERSION:-0.174.0}"; REPO=openai/codex
                 ASSET=codex-x86_64-unknown-linux-musl.tar.gz; UNPACK=find; BIN=codex
                 RELEASE_TAG="rust-v${CODEX_VERSION:-0.174.0}"
                 LICENSE_FILE=LICENSE; LICENSE_GREP='Apache License'; LICENSES='Apache-2.0'
                 CHECK="HOME=/tmp ./codex --version" ;;
        # PROPRIETARY (Anthropic Commercial Terms of Service): the native linux-x64 (glibc) binary, unmodified
        claude-code) VERSION="${CLAUDE_CODE_VERSION}"; REPO=anthropics/claude-code
                 ASSET=claude; UNPACK=raw; BIN=claude
                 ASSET_URL="https://downloads.claude.ai/claude-code-releases/${VERSION}/linux-x64/claude"
                 LICENSE_FILE=LICENSE.md; LICENSE_GREP='Anthropic PBC'
                 LICENSES='Proprietary (Anthropic Commercial Terms of Service)'
                 CHECK="HOME=/tmp DISABLE_AUTOUPDATER=1 ./claude --version" ;;
        # MIT (OpenHands/software-agent-sdk): no self-contained upstream release either -- the image
        # carries our reproducible bundle (fetch-openhands.sh: python-build-standalone 3.12 +
        # openhands-sdk + the coding tools, cross-installed for x86_64); the bundle's sha256 varies
        # across build hosts (uv resolves the >= tool constraints), so no pin gates it (as hermes):
        # OPENHANDS_BUNDLE overrides, else build.sh runs fetch-openhands.sh itself (its pinned
        # python-build-standalone asset gates the interpreter; TMPDIR keeps its scratch off /tmp).
        # The bundle's top-level members are python/ + site-packages/ (no wrapper dir), and the SDK
        # prints its banner on import (stderr) -- the check greps it out of the read-only mount
        openhands) VERSION="${OPENHANDS_VERSION}"; REPO=OpenHands/software-agent-sdk
                 ASSET="openhands-sdk-linux-x86_64.tar.gz"; UNPACK=tar; BIN=
                 RELEASE_TAG="v${VERSION}"
                 MOUNT=/opt/rl-tools/openhands
                 LICENSE_FILE=LICENSE; LICENSE_GREP='MIT License'; LICENSES=MIT
                 CHECK="HOME=/tmp PYTHONPATH=./site-packages ./python/bin/python3 -c 'import openhands.sdk' 2>&1 | grep -o 'OpenHands SDK v[0-9.]*'"
                 local ohdir="${WORK}/openhands"
                 if [[ ! -s "${ohdir}/${VERSION}/${ASSET}" ]]; then
                     mkdir -p "${ohdir}/tmp"
                     OPENHANDS_DIR="${ohdir}" OPENHANDS_VERSION="${VERSION}" TMPDIR="${ohdir}/tmp" \
                         bash "${HERE}/fetch-openhands.sh"
                 fi
                 LOCAL_ASSET="${OPENHANDS_BUNDLE:-${ohdir}/${VERSION}/${ASSET}}" ;;
        # PROPRIETARY (Google Antigravity Additional Terms of Service; no licence upstream, so a NOTICE): the static
        # musl x86_64 asset that antigravity.google/cli/install.sh installs, unmodified, as agy
        antigravity) VERSION="${ANTIGRAVITY_VERSION}"; REPO=google-antigravity/antigravity-cli
                 ASSET=cli_linux_x64_musl.tar.gz; UNPACK=find; BIN=agy
                 ASSET_URL="${ASSET_URLS[antigravity:${VERSION}]:-}"
                 # ANTIGRAVITY_ASSET: a local copy, still gated by the pin (the 1.5.30 URL is 404 since 2026-12-22)
                 [[ -z "${ANTIGRAVITY_ASSET:-}" ]] || LOCAL_ASSET="${ANTIGRAVITY_ASSET}"
                 [[ -n "${ASSET_URL}" ]] || { echo "ERROR: no asset URL for antigravity ${VERSION}; add it to ASSET_URLS in $0" >&2; exit 1; }
                 LICENSE_FILE=; LICENSE_GREP=; LICENSES='Proprietary (Google Antigravity Additional Terms of Service)'
                 NOTICE="Antigravity CLI ${VERSION} (agy), Copyright Google LLC. Proprietary; use is subject to the Google
Antigravity Additional Terms of Service (https://antigravity.google/terms). Unmodified release asset
${ASSET_URL}
(https://github.com/google-antigravity/antigravity-cli; installer https://antigravity.google/cli/install.sh)."
                 CHECK="HOME=/tmp AGY_CLI_DISABLE_AUTO_UPDATE=true ./agy --version" ;;
        *) echo "ERROR: unknown binary '$1' (chisel, opencode, pi, hermes, copilot, codex, claude-code, openhands, antigravity)" >&2; exit 1 ;;
    esac
    SUM="${SHA256[$1:${VERSION}]:-}"
    # the hermes and openhands bundle digests vary across build hosts: no pin
    if [[ -z "${LOCAL_ASSET:-}" ]]; then
        [[ -n "${SUM}" ]] || { echo "ERROR: no pinned sha256 for $1 ${VERSION}; add it to SHA256 in $0" >&2; exit 1; }
    fi
}

fetch() {  # url sha256 dest: download once into the cache, verified; a rename, never a partial file.
           # An empty sha256 skips the verification (hermes: the bundle's digest varies across build hosts);
           # a file:// url copies a local asset (the hermes bundle from fetch-hermes.sh).
    local url="$1" sum="$2" dest="$3"
    if [[ -n "${sum}" ]]; then
        if [[ -s "${dest}" ]] && echo "${sum}  ${dest}" | sha256sum -c --quiet - 2>/dev/null; then return; fi
    elif [[ -s "${dest}" ]]; then return; fi
    mkdir -p "$(dirname "${dest}")"
    curl -fsSL --retry 3 -o "${dest}.part" "${url}"
    if [[ -n "${sum}" ]]; then
        echo "${sum}  ${dest}.part" | sha256sum -c --quiet - || { echo "ERROR: checksum mismatch for ${url}" >&2; rm -f "${dest}.part"; exit 1; }
    fi
    mv -f "${dest}.part" "${dest}"
}

build_one() {
    local name="$1"; spec "${name}"
    local image="${IMAGE_PREFIX}/${name}:${VERSION}" ctx="${WORK}/context/${name}-${VERSION}"
    local asset="${WORK}/dl/${name}/${VERSION}/${ASSET}" dir
    echo "== ${name} ${VERSION}"

    local archive="${WORK}/${name}-${VERSION}.oci.tar"

    # hermes: the local bundle (fetch-hermes.sh's output); its digest varies, so no gate
    local url="${ASSET_URL:-https://github.com/${REPO}/releases/download/${RELEASE_TAG:-v${VERSION}}/${ASSET}}"
    [[ -z "${LOCAL_ASSET:-}" ]] || url="file://${LOCAL_ASSET}"
    fetch "${url}" "${SUM}" "${asset}"
    rm -rf "${ctx}"; dir="${ctx}/root/${VERSION}"; mkdir -p "${dir}"
    case "${UNPACK}" in
        gunzip) gunzip -c "${asset}" > "${dir}/${BIN}" ;;
        # claude-code: the asset is the binary itself
        raw)    cp "${asset}" "${dir}/${BIN}" ;;
        tar)    tar -xzf "${asset}" -C "${dir}" --no-same-owner ;;
        # hermes: the bundle wraps its tree in a hermes/ directory -> strip the leading component
        tarstrip) tar -xzf "${asset}" -C "${dir}" --no-same-owner --strip-components=1 ;;
        # copilot + codex: the asset's internal layout is not pinned (codex wraps a single member
        # named codex-x86_64-unknown-linux-musl, not codex), so unpack to a staging dir, locate the
        # single executable file (whatever its name) and install it under OUR name
        find)   mkdir -p "${ctx}/staging"; tar -xzf "${asset}" -C "${ctx}/staging" --no-same-owner
                local bin; bin="$(find "${ctx}/staging" -type f -perm -u+x | head -n 1)"
                [[ -n "${bin}" ]] || { echo "ERROR: no executable in ${ASSET}" >&2; exit 1; }
                cp "${bin}" "${dir}/${BIN}" ;;
    esac
    [[ -z "${BIN}" ]] || chmod 0555 "${dir}/${BIN}"
    if [[ -n "${LICENSE_FILE:-}" ]]; then
        curl -fsSL --retry 3 -o "${dir}/LICENSE" "https://raw.githubusercontent.com/${REPO}/${RELEASE_TAG:-v${VERSION}}/${LICENSE_FILE}"
        grep -q "${LICENSE_GREP}" "${dir}/LICENSE" || { echo "ERROR: ${name} LICENSE is not the expected '${LICENSE_GREP}' text" >&2; exit 1; }
    fi
    # no licence file upstream (antigravity): the terms the binary is under, and where it came from
    [[ -z "${NOTICE:-}" ]] || printf '%s\n' "${NOTICE}" > "${dir}/NOTICE"
    (cd "${dir}" && find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)
    chmod -R a-w "${ctx}/root"
    cp "${HERE}/Containerfile" "${ctx}/Containerfile"
    podman build --squash --platform linux/amd64 -t "${image}" \
        --build-arg "NAME=${name}" --build-arg "VERSION=${VERSION}" --build-arg "LICENSES=${LICENSES}" \
        --build-arg "SOURCE=https://github.com/${REPO}" "${ctx}"
    chmod -R u+w "${ctx}/root"

    if [[ "${SKIP_TEST:-0}" != 1 ]]; then
        # what a pod does: the image mounted read-only at a path, used from another container
        # (MOUNT: the pod's real mount point when it differs from the default here)
        local m="${MOUNT:-/opt/agent-bin/${name}}"
        podman run --rm --platform linux/amd64 --mount "type=image,source=${image},destination=${m}" "${TEST_IMAGE}" \
            sh -euc "cd ${m}/${VERSION}
                     echo \"files: \$(grep -c . SHA256SUMS), \$(du -sh . | cut -f1)\"
                     sha256sum -c --quiet SHA256SUMS && echo 'checksums: OK'
                     echo \"version: \$(${CHECK} 2>&1 | head -n 1)\"
                     if touch ${m}/probe 2>/dev/null; then echo 'FAIL: mount is writable'; exit 1; fi
                     echo 'ok: mounted read-only'"
    fi

    rm -f "${archive}"
    podman save --format oci-archive -o "${archive}" "${image}"
    echo "== ${image} -> ${archive} ($(du -h "${archive}" | cut -f1))"
    if [[ -n "${PUSH_TO:-}" ]]; then
        skopeo copy "oci-archive:${archive}" "docker://${PUSH_TO}/${name}:${VERSION}"
        echo "== pushed ${PUSH_TO}/${name}:${VERSION}"
    fi
}

(( $# )) || set -- chisel opencode pi hermes copilot codex claude-code openhands antigravity
for n in "$@"; do spec "${n}"; done   # fail early on an unknown name or a missing pin
for n in "$@"; do build_one "${n}"; done
