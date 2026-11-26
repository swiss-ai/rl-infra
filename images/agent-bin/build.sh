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

# name:version -> sha256 of the release asset; add a line per new version
declare -A SHA256=(
    [chisel:1.12.0]=f3f180f1d93aa72cce4e6386f98cc06569a0146fbd65eb4423cf83e6434bcfe6     # chisel_1.12.0_linux_amd64.gz
    [opencode:1.17.11]=36064327d5a3fba662264f5726f517eafa26d1aefb0d59bc95e66bddccf3497b  # opencode-linux-x64-baseline.tar.gz
    [pi:1.5.2]=811c6f2c9e7aaee252b5404252e556fb713aa209c1f7f924226aa77d4ef70cb5          # pi-linux-x64.tar.gz
)

# per binary: version, repo, release asset, how to unpack it, licence path, the command the test runs
# (relative to /<mount>/<version>; HOME=/tmp because the mount is read-only)
spec() {
    case "$1" in
        chisel)   VERSION="${CHISEL_VERSION}"; REPO=jpillora/chisel
                  ASSET="chisel_${VERSION}_linux_amd64.gz"; UNPACK=gunzip; BIN=chisel
                  CHECK="./chisel --version" ;;
        # glibc x86_64 without AVX2 (the Breithorn sandboxes are amd64)
        opencode) VERSION="${OPENCODE_VERSION}"; REPO=anomalyco/opencode
                  ASSET=opencode-linux-x64-baseline.tar.gz; UNPACK=tar; BIN=opencode
                  CHECK="HOME=/tmp ./opencode --version" ;;
        # glibc x86_64, bun-linux-x64-baseline; the binary needs the files next to it (themes, wasm, docs)
        pi)       VERSION="${PI_VERSION}"; REPO=earendil-works/pi
                  ASSET=pi-linux-x64.tar.gz; UNPACK=tar; BIN=pi/pi
                  CHECK="HOME=/tmp ./pi/pi --version" ;;
        *) echo "ERROR: unknown binary '$1' (chisel, opencode, pi)" >&2; exit 1 ;;
    esac
    SUM="${SHA256[$1:${VERSION}]:-}"
    [[ -n "${SUM}" ]] || { echo "ERROR: no pinned sha256 for $1 ${VERSION}; add it to SHA256 in $0" >&2; exit 1; }
}

fetch() {  # url sha256 dest: download once into the cache, verified; a rename, never a partial file
    local url="$1" sum="$2" dest="$3"
    if [[ -s "${dest}" ]] && echo "${sum}  ${dest}" | sha256sum -c --quiet - 2>/dev/null; then return; fi
    mkdir -p "$(dirname "${dest}")"
    curl -fsSL --retry 3 -o "${dest}.part" "${url}"
    echo "${sum}  ${dest}.part" | sha256sum -c --quiet - || { echo "ERROR: checksum mismatch for ${url}" >&2; rm -f "${dest}.part"; exit 1; }
    mv -f "${dest}.part" "${dest}"
}

build_one() {
    local name="$1"; spec "${name}"
    local image="${IMAGE_PREFIX}/${name}:${VERSION}" ctx="${WORK}/context/${name}-${VERSION}"
    local asset="${WORK}/dl/${name}/${VERSION}/${ASSET}" dir
    echo "== ${name} ${VERSION}"
    fetch "https://github.com/${REPO}/releases/download/v${VERSION}/${ASSET}" "${SUM}" "${asset}"
    rm -rf "${ctx}"; dir="${ctx}/root/${VERSION}"; mkdir -p "${dir}"
    case "${UNPACK}" in
        gunzip) gunzip -c "${asset}" > "${dir}/${BIN}" ;;
        tar)    tar -xzf "${asset}" -C "${dir}" --no-same-owner ;;
    esac
    chmod 0555 "${dir}/${BIN}"
    curl -fsSL --retry 3 -o "${dir}/LICENSE" "https://raw.githubusercontent.com/${REPO}/v${VERSION}/LICENSE"
    grep -q 'MIT License' "${dir}/LICENSE" || { echo "ERROR: ${name} LICENSE is not the expected MIT text" >&2; exit 1; }
    (cd "${dir}" && find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)
    chmod -R a-w "${ctx}/root"
    cp "${HERE}/Containerfile" "${ctx}/Containerfile"
    podman build --squash --platform linux/amd64 -t "${image}" \
        --build-arg "NAME=${name}" --build-arg "VERSION=${VERSION}" --build-arg "LICENSES=MIT" \
        --build-arg "SOURCE=https://github.com/${REPO}" "${ctx}"
    chmod -R u+w "${ctx}/root"

    if [[ "${SKIP_TEST:-0}" != 1 ]]; then
        # what a pod does: the image mounted read-only at a path, used from another container
        local m="/opt/agent-bin/${name}"
        podman run --rm --platform linux/amd64 --mount "type=image,source=${image},destination=${m}" "${TEST_IMAGE}" \
            sh -euc "cd ${m}/${VERSION}
                     echo \"files: \$(grep -c . SHA256SUMS), \$(du -sh . | cut -f1)\"
                     sha256sum -c --quiet SHA256SUMS && echo 'checksums: OK'
                     echo \"version: \$(${CHECK} 2>&1 | head -n 1)\"
                     if touch ${m}/probe 2>/dev/null; then echo 'FAIL: mount is writable'; exit 1; fi
                     echo 'ok: mounted read-only'"
    fi

    local archive="${WORK}/${name}-${VERSION}.oci.tar"
    rm -f "${archive}"
    podman save --format oci-archive -o "${archive}" "${image}"
    echo "== ${image} -> ${archive} ($(du -h "${archive}" | cut -f1))"
    if [[ -n "${PUSH_TO:-}" ]]; then
        skopeo copy "oci-archive:${archive}" "docker://${PUSH_TO}/${name}:${VERSION}"
        echo "== pushed ${PUSH_TO}/${name}:${VERSION}"
    fi
}

(( $# )) || set -- chisel opencode pi
for n in "$@"; do spec "${n}"; done   # fail early on an unknown name or a missing pin
for n in "$@"; do build_one "${n}"; done
