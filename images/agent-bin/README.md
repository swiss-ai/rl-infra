# Agent Binaries as Image Volumes
Instead of downloading the binary of the harness and `chisel` (reverse proxy) in every sandbox, they are already there.
This is done by mounting images in `/opt/rl-tools/${name}`.

## The fetch scripts (relocated from rl-infra `backends/nemo-rl/apertus2/`, 2026-12-11)

The `fetch-*.sh` scripts in this directory are the original bundle builders from the rl-infra
`chonk-sc-*` branches, relocated here when the upload distribution was removed from that repo
(the OCI images replace it entirely: nothing is uploaded into the sandboxes any more, every
agent arrives on the read-only `/opt/rl-tools/<name>/<version>/` mount). They are kept as the
record of how the bundles these images are built from were produced — the pinned versions,
assets, sha256 digests and layouts — next to `build.sh`, which turns the same inputs into the
images. `build.sh` invokes `fetch-openhands.sh` itself for the openhands image (it builds the
bundle into `$WORK/openhands/` when `OPENHANDS_BUNDLE` is unset); the others it re-fetches with
its own pins and its own fetch paths. `fetch-chisel.sh` additionally documents where the node-side (arm64) client binary for
`CHISEL_DIR` comes from, which rl-infra's launcher no longer fetches itself.

`fetch-antigravity.sh` and `fetch-claude-code.sh` are copies (2026-12-22): rl-infra's upload paths still use them.

The images that are currently pulled from the registry are:
- `rl-registry.swissai.svc.cscs.ch/rl-tools/opencode:latest`
- `rl-registry.swissai.svc.cscs.ch/rl-tools/pi:latest`
- `rl-registry.swissai.svc.cscs.ch/rl-tools/chisel:latest`
- `rl-registry.swissai.svc.cscs.ch/rl-tools/hermes:latest`
- `rl-registry.swissai.svc.cscs.ch/rl-tools/copilot:latest`
- `rl-registry.swissai.svc.cscs.ch/rl-tools/codex:latest`
- `rl-registry.swissai.svc.cscs.ch/rl-tools/claude-code:latest`
- `rl-registry.swissai.svc.cscs.ch/rl-tools/openhands:latest` (OpenHands SDK 1.66.0: python-build-standalone 3.12 + `openhands-sdk` + the coding tools, our reproducible bundle from fetch-openhands.sh; MIT)
- `rl-registry.swissai.svc.cscs.ch/rl-tools/antigravity:latest`

Please notice the following:
- Since pods pulls the image with the tag `latest` they can be updated without creating a ticket at CSCS.
- However, adding a new binary still requires opening a ticket.
- The project is currently public on the registry.
- The images are shared between all sandboxes, thus less memory consumption.


## The images
Built `FROM scratch`: no OS, no shell, no entrypoint, one layer, linux/amd64, all MIT. The image root is the
mount point; the release's files sit unpacked in a directory named after the version:

| image | content | size (archive) |
|---|---|---|
| `chisel:1.12.0` | `/1.12.0/chisel` (static) | 12 MB (4.7 MB) |
| `opencode:1.17.11` | `/1.17.11/opencode` (glibc, x64 baseline: no AVX2) | 160 MB (56 MB) |
| `pi:1.5.2` | `/1.5.2/pi/pi` + the release tree it needs (themes, wasm, docs; 208 files) | 125 MB (59 MB) |
| `hermes:0.23.6` | `/0.23.6/...` our reproducible bundle (fetch-hermes.sh: CPython 3.14, the locked deps, the source tree, ripgrep, `bin/hermes`); MIT; the bundle's sha256 varies across build hosts, so `HERMES_BUNDLE` names the tarball and no pin gates it | ~420 MB (112 MB) |
| `copilot:1.0.121` | `/1.0.121/copilot` (the x86_64 release asset `copilot-linux-x64.tar.gz`, unmodified; **PROPRIETARY**, the GitHub Copilot CLI License) | ~175 MB (175 MB) |
| `codex:0.174.0` | `/0.174.0/codex` (the x86_64 release asset `codex-x86_64-unknown-linux-musl.tar.gz` — a static musl Rust binary, no Node/npm; **Apache-2.0**; the release tag is `rust-v<version>`) | ~279 MB (118 MB) |
| `claude-code:2.1.326` | `/2.1.326/claude` (the native linux-x64 (glibc) binary from `downloads.claude.ai`, unmodified; **PROPRIETARY**, Anthropic's Commercial Terms of Service) | ~371 MB (169 MB) |
| `openhands:1.66.0` | `/1.66.0/{python,site-packages}` our reproducible bundle (fetch-openhands.sh: python-build-standalone 3.12, `openhands-sdk` 1.66.0 + the coding tools, cross-installed for x86_64; 18,500 files, 455 MB) — MIT; the bundle's sha256 varies across build hosts (uv resolves the `>=` tool constraints), so `OPENHANDS_BUNDLE` names the tarball and no pin gates it | ~455 MB (145 MB) |
| `antigravity:1.5.30` | `/1.5.30/agy` (the static musl x86_64 asset of `antigravity.google/cli/install.sh`, unmodified; **PROPRIETARY**, the Google Antigravity Additional Terms of Service; a `NOTICE` instead of a `LICENSE`) | ~310 MB (113 MB) |

Each version directory also holds the upstream `LICENSE` (same tag) and `SHA256SUMS` of all its files.
Versioned directories let one image carry several versions later, so pushing an update never changes the
files that a running training uses (it asks for its own version's path).

## Build

```
WORK=<build dir> bash images/agent-bin/build.sh                 # all nine; or name some: chisel pi hermes copilot codex claude-code openhands antigravity
HERMES_BUNDLE=<the fetch-hermes.sh bundle> WORK=... bash images/agent-bin/build.sh hermes   # the hermes input
PUSH_TO=<registry>/<project> WORK=... bash images/agent-bin/build.sh   # also push (after skopeo login)
```

`HERMES_BUNDLE` (required for the hermes image): the tarball `fetch-hermes.sh` writes — Hermes publishes no
self-contained upstream release, so the image carries our bundle as the "release"; its sha256 varies across
build hosts (fetch-hermes.sh prints it, not gates it), so no pin gates it here either. The openhands image
is the same idea: `fetch-openhands.sh` builds the bundle (python-build-standalone 3.12 + `openhands-sdk`
1.66.0 + the coding tools, cross-installed for x86_64 with uv), and `build.sh` runs it itself into
`$WORK/openhands/` when `OPENHANDS_BUNDLE` is unset (its `TMPDIR` stays off `/tmp`); the SDK prints its
banner (`OpenHands SDK v1.66.0`) on import — the check greps it out of the read-only mount at
`/opt/rl-tools/openhands/1.66.0/`. The copilot image
fetches the official x86_64 release asset directly (`copilot-linux-x64.tar.gz`, the pinned sha256 in
build.sh) — **never run the installer on an aarch64 host** (it would install the aarch64 binary, which
cannot exec in the x86_64 sandboxes). The antigravity 1.5.30 asset is 404 upstream since 2026-12-22: build it
with `ANTIGRAVITY_ASSET=<a local copy of cli_linux_x64_musl.tar.gz>` (the pin still gates it).

Needs podman (and skopeo for pushing), internet for the GitHub releases. Per binary: downloads the release
asset into `$WORK/dl` and checks it against the sha256 pinned in `build.sh` (the asset's digest in the GitHub
release API), adds the licence, builds one squashed layer, then mounts the image read-only into a Debian
container (`--mount type=image`, the same thing a pod does), checks the sums, runs `--version` and checks that
the mount is read-only. Writes `$WORK/<name>-<version>.oci.tar`; push by hand with
`skopeo copy oci-archive:$WORK/<name>-<version>.oci.tar docker://<registry>/<project>/<name>:<version>`
(or `podman push localhost/agent-bin/<name>:<version> docker://...` without skopeo).

A new version: add its sha256 to `SHA256` in `build.sh` and run with e.g. `PI_VERSION=<version>`.

## Test on the cluster

`test-pod.yaml`: a Debian pod (runtime class gVisor) with the three images mounted at
`/opt/agent-bin/<name>`; its log on success:

```
chisel 1.12.0: checksums OK, version 1.12.0
opencode 1.17.11: checksums OK, version 1.17.11
pi 1.5.2: checksums OK, version 1.5.2
ok: all three image volumes mounted read-only, binaries run
```

Needs image volume support in the cluster (the Kubernetes `ImageVolume` feature on API server and kubelets,
and a container runtime that implements it). Whether image volumes work under gVisor is the main thing to
find out.

