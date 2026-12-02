#!/bin/bash
# Build the Hermes Agent bundle (github.com/NousResearch/hermes-agent, MIT) into HERMES_DIR once per run.
# Hermes publishes no self-contained release (GitHub releases have no assets, PyPI stops at 0.19.0 and its
# setup.py refuses wheels), and Harbor's own Hermes agent runs install.sh in every sandbox (git clone, uv,
# Python download, 6-10 min). Gym patch 0052 (HermesNemoGym, hermes_install: upload) uploads this bundle
# instead, so the sandboxes need no internet, no Python and no git/curl:
#   hermes/python/        python-build-standalone CPython (glibc >= 2.17; the wheels need 2.28), the one Hermes pins (pm/lock.json),
#                         Hermes's locked dependencies (uv.lock, hashes required) in its site-packages
#   hermes/hermes-agent/  the source tree at the tag (Hermes runs from a checkout; tests, docs site, desktop
#                         and web apps left out), on sys.path through hermes-agent.pth
#   hermes/bin/hermes     launcher (hermes_cli.main.main() with the bundle's bin/ on PATH)
#   hermes/bin/rg         ripgrep, static musl, the one Hermes pins (its search tool falls back to `rg` on PATH)
# Every input is pinned (commit, sha256 of each download, uv.lock hashes) and the archive is written
# reproducibly (sorted, fixed mtime/owner, gzip -n), so it must come out with the pinned sha256 below, the same
# pin as the Gym adapter's. Run on a login node (needs internet; any arch: the x86_64 wheels are selected with
# uv's --python-platform, nothing of the bundle is executed here); idempotent.
#   HERMES_DIR=$SCRATCH/hermes bash backends/nemo-rl/apertus2/fetch-hermes.sh
# Leaves HERMES_DIR/<version>/<asset>, the layout harbor_agent_kwargs.hermes_archive_dir expects.
# HERMES_SHA256=<sum> overrides the pin (a new version: build, check, then pin the printed sum here and in Gym).
set -euo pipefail
umask 022
HERMES_VERSION="${HERMES_VERSION:-0.23.6}"
HERMES_DIR="${HERMES_DIR:?set HERMES_DIR}"
ASSET="hermes-agent-${HERMES_VERSION}-linux-x64.tar.gz"
declare -A COMMIT=(  # the commit tag v<version> points to (annotated tag)
    [0.23.6]=a6d60eda2aa6d0bf59189a79647ca8e35600a141
)
declare -A SHA256=(  # of the bundle this script builds; the same pin as the Gym adapter
    [0.23.6]=bf69a7ec1b436a59bb5899d2eba439bff5486f398a2ff501e6fea5edb7585d50
)
commit="${COMMIT[${HERMES_VERSION}]:-}"
sum="${HERMES_SHA256:-${SHA256[${HERMES_VERSION}]:-}}"
[[ -n "${commit}" && -n "${sum}" ]] || { echo "ERROR: no pinned commit/sha256 for Hermes ${HERMES_VERSION}; add them here" >&2; exit 1; }
f="${HERMES_DIR}/${HERMES_VERSION}/${ASSET}"
if [[ -s "${f}" ]] && echo "${sum}  ${f}" | sha256sum -c --quiet - 2>/dev/null; then
    echo "== Hermes ${HERMES_VERSION} in ${f}"
    exit 0
fi

# Pins from Hermes's pm/lock.json at that commit (python, ripgrep for the sandbox; uv for this host). Python is
# the same release's install_only_stripped variant (pm pins install_only: libpython with symbols, +110 MB).
PY_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261021/cpython-3.14.9+20261021-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
PY_SHA=561e91c1cadf30e84aec94d1917384ae3267e5f3e6e135e51fd1578bb19f4064
RG_URL=https://github.com/BurntSushi/ripgrep/releases/download/15.2.0/ripgrep-15.2.0-x86_64-unknown-linux-musl.tar.gz
RG_SHA=33e15bcf1624b25cdd2a55813a47a2f95dbe126268203e76aa6a585d1e7b149c
case "$(uname -m)" in
    x86_64)
        UV_URL=https://github.com/astral-sh/uv/releases/download/0.13.5/uv-x86_64-unknown-linux-gnu.tar.gz
        UV_SHA=f68d291c75783122dad58ab77def0e13f3233f358731db5d6d7e8715603b928f
        HOSTPY_URL="${PY_URL}" HOSTPY_SHA="${PY_SHA}" ;;
    aarch64)
        UV_URL=https://github.com/astral-sh/uv/releases/download/0.13.5/uv-aarch64-unknown-linux-gnu.tar.gz
        UV_SHA=4bb69cf95ed13f23713bb7bc09f241896ea0c75b7c557e615a20604b82f9c403
        HOSTPY_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261021/cpython-3.14.9+20261021-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz
        HOSTPY_SHA=6f77731d85a14ed848dd4041478cd3ed511523caa3d896b84b436a7edf13cf62 ;;
    *) echo "ERROR: no pinned uv for $(uname -m)" >&2; exit 1 ;;
esac
# glibc floor of the wheels: 2.28 (Pillow 13, a core dependency, has no older wheels; the interpreter needs 2.17).
# Images with an older glibc (Ubuntu 18.04, Debian 9, CentOS 7) cannot run this bundle.
WHEEL_PLATFORM=x86_64-manylinux_2_28
# left out of the source tree: tests, docs site, desktop/web apps, contributor data (not imported by the CLI)
EXCLUDE=(tests tests-js website apps web ui-tui contributors .github)

mkdir -p "$(dirname "${f}")"
work=$(mktemp -d "${HERMES_DIR}/.build.XXXXXX")
trap 'rm -rf "${work}"' EXIT
fetch() {  # url sha256 dest
    curl -fsSL --retry 3 -o "$3" "$1"
    echo "$2  $3" | sha256sum -c --quiet - || { echo "ERROR: checksum mismatch for $1" >&2; exit 1; }
}
fetch "${PY_URL}" "${PY_SHA}" "${work}/python.tar.gz"
fetch "${RG_URL}" "${RG_SHA}" "${work}/rg.tar.gz"
fetch "${UV_URL}" "${UV_SHA}" "${work}/uv.tar.gz"
mkdir -p "${work}/uv" "${work}/rg" "${work}/hostpy"
tar -xzf "${work}/uv.tar.gz" -C "${work}/uv" --strip-components=1
tar -xzf "${work}/rg.tar.gz" -C "${work}/rg" --strip-components=1
if [[ "${HOSTPY_URL}" == "${PY_URL}" ]]; then
    tar -xzf "${work}/python.tar.gz" -C "${work}/hostpy"
else
    fetch "${HOSTPY_URL}" "${HOSTPY_SHA}" "${work}/hostpy.tar.gz"
    tar -xzf "${work}/hostpy.tar.gz" -C "${work}/hostpy"
fi
uv="${work}/uv/uv"
export UV_NO_CONFIG=1 UV_CACHE_DIR="${work}/uv-cache" UV_PYTHON_DOWNLOADS=never

git -c advice.detachedHead=false clone -q --depth 1 --branch "v${HERMES_VERSION}" https://github.com/NousResearch/hermes-agent.git "${work}/src"
actual=$(git -C "${work}/src" rev-parse HEAD)
[[ "${actual}" == "${commit}" ]] || { echo "ERROR: tag v${HERMES_VERSION} is ${actual}, pinned ${commit}" >&2; exit 1; }
mtime=$(git -C "${work}/src" log -1 --format=%ct)

b="${work}/stage/hermes"
mkdir -p "${b}/bin" "${b}/hermes-agent"
pathspec=(.)
for d in "${EXCLUDE[@]}"; do pathspec+=(":(exclude)${d}"); done
git -C "${work}/src" archive --format=tar HEAD -- "${pathspec[@]}" | tar -x -C "${b}/hermes-agent"
# The install stamp Hermes's own packagers write (scripts/write_install_stamp.py, read by hermes_cli/version_info.py):
# without it and without .git, `hermes --version` prints "vunknown". No build time in it (reproducible);
# updateMechanism external: nothing in the sandbox updates itself.
printf '{"schemaVersion": 2, "commit": "%s", "commitDate": %s, "branch": null, "dirty": false, "source": "build", "updateMechanism": "external", "baseVersion": "%s", "displayVersion": "%s", "distance": 0, "tag": "v%s"}\n' \
    "${commit}" "${mtime}" "${HERMES_VERSION}" "${HERMES_VERSION}" "${HERMES_VERSION}" > "${b}/hermes-agent/install-stamp.json"
tar -xzf "${work}/python.tar.gz" -C "${b}"     # -> python/
site="${b}/python/lib/python3.14/site-packages"

# the locked runtime dependencies (no extras, no dev groups), with their hashes
(cd "${work}/src" && "${uv}" export --frozen --no-dev --no-emit-project --format requirements-txt \
    --output-file "${work}/requirements.txt" >/dev/null)
"${uv}" pip install --quiet --python "${work}/hostpy/python/bin/python3" --target "${site}" \
    --python-platform "${WHEEL_PLATFORM}" --python-version 3.14 --only-binary :all: --no-deps \
    --require-hashes --link-mode copy --no-compile -r "${work}/requirements.txt"
# the dependencies' console scripts: their shebang is this build's host python (not reproducible, useless in the
# sandbox); also their lines in the RECORDs
rm -rf "${site}/bin"
find "${site}" -path '*.dist-info/RECORD' -exec sed -i '/^bin\//d' {} +
# relative to site-packages (site.addpackage joins it with the site dir)
echo "../../../../hermes-agent" > "${site}/hermes-agent.pth"

install -m 755 "${work}/rg/rg" "${b}/bin/rg"
install -m 644 "${work}/rg/UNLICENSE" "${b}/bin/rg.UNLICENSE"
install -m 644 "${work}/rg/LICENSE-MIT" "${b}/bin/rg.LICENSE-MIT"
cat > "${b}/bin/hermes" <<'EOF'
#!/bin/sh
# Hermes Agent from this bundle: the bundle's python, the checkout on sys.path (hermes-agent.pth), rg on PATH.
b=$(cd "$(dirname "$0")/.." && pwd -P)
PATH="$b/bin:$PATH"
export PATH
exec "$b/python/bin/python3" -c 'import sys; from hermes_cli.main import main; sys.exit(main())' "$@"
EOF
chmod 755 "${b}/bin/hermes"
{
    echo "hermes-agent ${HERMES_VERSION} ${commit}"
    echo "python ${PY_URL} ${PY_SHA}"
    echo "ripgrep ${RG_URL} ${RG_SHA}"
    echo "dependencies: uv.lock (no extras), ${WHEEL_PLATFORM}, built with uv 0.13.5"
    echo "left out of the source tree: ${EXCLUDE[*]}"
} > "${b}/BUILD-INFO"

tmp="${f}.part.$$"
trap 'rm -rf "${work}" "${tmp}"' EXIT
tar --sort=name --mtime="@${mtime}" --owner=0 --group=0 --numeric-owner --format=gnu --hard-dereference \
    -C "${work}/stage" -cf - hermes | gzip -n -6 > "${tmp}"
actual=$(sha256sum "${tmp}" | cut -d' ' -f1)
if [[ "${actual}" != "${sum}" ]]; then
    echo "ERROR: Hermes ${HERMES_VERSION} bundle sha256 ${actual}, pinned ${sum} (not reproduced; kept ${tmp%.part.*}.mismatch)" >&2
    mv -f "${tmp}" "${f}.mismatch"
    exit 1
fi
# a rename, never an overwrite in place: running jobs that read the old file keep reading it
mv -f "${tmp}" "${f}"
echo "== Hermes ${HERMES_VERSION} built to ${f} ($(du -h "${f}" | cut -f1))"
