# Container spec helpers, sourced by setup.sh and launch.sh. A stack describes its container once,
# as an EDF template (CONTAINER_SPEC, backends/nemo-rl/env/edf.toml.template), and the cluster profile's
# CONTAINER_RUNTIME decides how it is used:
#   edf    CSCS Container Engine: the rendered template is installed as ~/.edf/<EDF_NAME>.toml
#          and jobs run with --environment=<EDF_NAME>.
#   pyxis  enroot/pyxis (e.g. HANGANG, which has no EDF support): the rendered template becomes
#          CONTAINER, MOUNTS and PYXIS_EXTRA_ARGS for ray.sub, and its [env] (plus the profile's
#          SITE_ENV) is exported for the job, as pyxis passes the host environment in.

# A value for the right-hand side of the sed commands below: package lists hold "|" (the separator) and may hold "&".
_sed_escape() { printf '%s' "$1" | sed -e 's/[\\|&]/\\&/g'; }

# Renders CONTAINER_SPEC to stdout: @@VAR@@ placeholders from the environment, and the
# @@SITE_MOUNTS@@ line as one mount per line (the profile's SITE_MOUNTS).
container_render() {
    local uv_link_mode="${IFGYM_UV_LINK_MODE:-copy}"
    case "${uv_link_mode}" in
        copy|hardlink) ;;
        *) echo "ERROR: unsupported IFGYM_UV_LINK_MODE '${uv_link_mode}' (copy or hardlink)" >&2; return 1 ;;
    esac
    awk -v mounts="${SITE_MOUNTS[*]-}" '
        /^[[:space:]]*@@SITE_MOUNTS@@[[:space:]]*$/ {
            n = split(mounts, m, " ")
            for (i = 1; i <= n; i++) printf "  \"%s\",\n", m[i]
            next
        }
        { print }
    ' "${CONTAINER_SPEC}" | sed \
        -e "s|@@IMAGE_WORK@@|${IMAGE_WORK}|g" \
        -e "s|@@NEMO_RL_DIR@@|${NEMO_RL_DIR}|g" \
        -e "s|@@SCRATCH@@|${SCRATCH}|g" \
        -e "s|@@VLLM_CACHE_ROOT@@|${VLLM_CACHE_ROOT:-${SCRATCH}/vllm_cache}|g" \
        -e "s|@@GYM_VENV_DIR@@|${GYM_VENV_DIR:-${SCRATCH}/nemo-rl-apertus2/gym-venvs}|g" \
        -e "s|@@UV_CACHE_DIR@@|${JOB_UV_CACHE_DIR:-${SCRATCH}/.cache/uv}|g" \
        -e "s|@@PYDEPS@@|${PYDEPS:-}|g" \
        -e "s|@@PYDEPS_PKGS@@|$(_sed_escape "${PYDEPS_PKGS:-}")|g" \
        -e "s|@@PYDEPS_PKGS_PY313@@|$(_sed_escape "${PYDEPS_PKGS_PY313:-}")|g" \
        -e "s|@@MEGATRON_DIR@@|${MEGATRON_DIR:-}|g" \
        -e "s|@@BRIDGE_DIR@@|${BRIDGE_DIR:-}|g" \
        -e "s|@@VLLM_RUNNER@@|${VLLM_RUNNER:-}|g" \
        -e "s|@@VLLM_APERTUS2@@|${VLLM_APERTUS2:-}|g" \
        -e "s|@@UV_LINK_MODE@@|${uv_link_mode}|g"
}

# edf: installs the rendered spec as ~/.edf/<EDF_NAME>.toml (the old one is backed up if it differs).
container_install_edf() {
    local edf_file="${HOME}/.edf/${EDF_NAME}.toml" rendered
    mkdir -p "${HOME}/.edf"
    rendered="$(mktemp)"
    container_render > "${rendered}"
    if [[ -f "${edf_file}" ]] && cmp -s "${rendered}" "${edf_file}"; then
        echo "== EDF up to date: ${edf_file}"
        rm -f "${rendered}"
    else
        if [[ -f "${edf_file}" ]]; then
            cp "${edf_file}" "${edf_file}.bak.$(date +%Y%m%d-%H%M%S)"
            echo "== EDF changed; previous version backed up next to it"
        fi
        mv "${rendered}" "${edf_file}"
        echo "== EDF written: ${edf_file}"
    fi
}

# Build a compiler- and image-specific HANGANG preload once in the user's scratch cache.
# The cache is append-only: changed inputs create a new name and existing artifacts are never
# overwritten. The single lock keeps concurrent launchers from compiling the same artifact twice.
container_hangang_preload_cache_root() {
    local user_scratch scratch_root resolved_user_scratch resolved_scratch cache_root resolved_cache
    [[ -n "${USER:-}" ]] || { echo "ERROR: USER is required for the HANGANG preload cache." >&2; return 1; }
    user_scratch="$(realpath -m -- "/scratch/${USER}")" || return 1
    scratch_root="${SCRATCH:-/scratch/${USER}}"
    resolved_scratch="$(realpath -m -- "${scratch_root}")" || return 1
    case "${resolved_scratch}" in
        "${user_scratch}"|"${user_scratch}"/*) ;;
        *) echo "ERROR: HANGANG preload cache must be under ${user_scratch}: ${resolved_scratch}" >&2; return 1 ;;
    esac
    cache_root="${resolved_scratch}/ifgym/runtime-cache/preload"
    resolved_cache="$(realpath -m -- "${cache_root}")" || return 1
    case "${resolved_cache}" in
        "${user_scratch}"/*) printf '%s\n' "${resolved_cache}" ;;
        *) echo "ERROR: HANGANG preload cache resolves outside ${user_scratch}: ${resolved_cache}" >&2; return 1 ;;
    esac
}

# Usage: container_cached_preload SOURCE CACHE_ROOT COMPILER IMAGE_IDENTITY
# Returns the published shared-object path on stdout. CACHE_ROOT is validated by the caller.
container_cached_preload() {
    local source="$1" cache_root="$2" compiler="$3" image_identity="$4"
    local gcc_path gcc_version target source_sha flags key lib lock_file temporary
    local -a compile_flags=(-O2 -Wall -shared -fPIC)
    [[ -f "${source}" ]] || { echo "ERROR: preload source is missing: ${source}" >&2; return 1; }
    gcc_path="$(command -v -- "${compiler}")" || {
        echo "ERROR: preload compiler is unavailable: ${compiler}" >&2; return 1;
    }
    gcc_path="$(realpath -e -- "${gcc_path}")" || return 1
    gcc_version="$("${gcc_path}" -dumpfullversion -dumpversion)" || return 1
    target="$("${gcc_path}" -dumpmachine)" || return 1
    source_sha="$(sha256sum -- "${source}")" || return 1
    source_sha="${source_sha%% *}"
    flags="${compile_flags[*]}"
    key="$(printf '%s\n' "${source_sha}" "${gcc_path}" "${gcc_version}" \
        "${target}" "${flags}" "${image_identity}" | sha256sum)" || return 1
    key="${key%% *}"
    lib="${cache_root}/lib$(basename "${source}" .c)-${key}.so"
    lock_file="${cache_root}/.build.lock"
    mkdir -p -- "${cache_root}" || return 1
    (
        local lock_fd
        exec {lock_fd}>>"${lock_file}" || exit 1
        if ! flock -x -w 120 "${lock_fd}"; then
            echo "ERROR: timed out waiting for HANGANG preload cache lock: ${lock_file}" >&2
            exit 1
        fi
        if [[ -e "${lib}" || -L "${lib}" ]]; then
            if [[ ! -f "${lib}" || -L "${lib}" || ! -s "${lib}" ]]; then
                echo "ERROR: invalid existing HANGANG preload cache artifact; preserving it: ${lib}" >&2
                exit 1
            fi
        else
            temporary="${cache_root}/.$(basename "${lib}").partial.$$.${RANDOM}"
            if ! "${gcc_path}" "${compile_flags[@]}" -o "${temporary}" "${source}"; then
                echo "ERROR: cannot build HANGANG preload source: ${source}" >&2
                exit 1
            fi
            if [[ ! -s "${temporary}" ]]; then
                echo "ERROR: compiler produced an empty HANGANG preload: ${temporary}" >&2
                exit 1
            fi
            mv -- "${temporary}" "${lib}" || exit 1
        fi
        printf '%s\n' "${lib}"
    )
}

# SITE_PRELOAD: C sources (relative to the repository) are built as shared libraries and added
# to SITE_ENV as LD_PRELOAD. Non-HANGANG sites retain their per-run build behavior.
container_build_preload() {
    local src lib image_path image_identity cache_root
    local -a libs=()
    for src in "${SITE_PRELOAD[@]+"${SITE_PRELOAD[@]}"}"; do
        if [[ "${SITE:-}" == hangang ]]; then
            cache_root="$(container_hangang_preload_cache_root)" || return 1
            image_path="${IMAGE_WORK:-${APERTUS2_IMAGE_WORK:-}}"
            image_identity="unavailable"
            if [[ -n "${image_path}" && -e "${image_path}" ]]; then
                image_identity="${image_path}|$(stat -Lc '%d:%i:%s:%y' -- "${image_path}")" || return 1
            elif [[ -n "${image_path}" ]]; then
                image_identity="${image_path}|missing"
            fi
            lib="$(container_cached_preload "${_RL_INFRA_ROOT}/${src}" \
                "${cache_root}" "${PRELOAD_CC:-gcc}" "${image_identity}")" || return 1
        else
            lib="${OUT}/preload/lib$(basename "${src}" .c).so"
            if [[ ! "${lib}" -nt "${_RL_INFRA_ROOT}/${src}" ]]; then
                mkdir -p "${OUT}/preload"
                # Build beside it and rename, so a running job never maps a half-written library.
                gcc -O2 -Wall -shared -fPIC -o "${lib}.$$" "${_RL_INFRA_ROOT}/${src}" \
                    && mv -f "${lib}.$$" "${lib}" || { echo "ERROR: cannot build ${src}" >&2; return 1; }
            fi
        fi
        libs+=("${lib}")
    done
    if (( ${#libs[@]} )); then
        SITE_ENV+=("LD_PRELOAD=$(IFS=:; echo "${libs[*]}")")
    fi
}

# pyxis: sets CONTAINER, MOUNTS and PYXIS_EXTRA_ARGS (exported, for ray.sub) and exports the
# spec's [env] and SITE_ENV. EDF-only parts are dropped: [annotations] (CSCS hooks) and PATH
# (the CE does not apply the image's own environment, pyxis does). Every exported variable is
# listed in --container-env so that it also replaces a value the image sets itself.
container_pyxis_env() {
    local kind a b mounts=() names=() writable=0 kv site_extra_roots duplicate name
    local inherited_nemo_gym_extra_roots="${NEMO_GYM_EXTRA_ROOTS:-}"
    container_build_preload || return 1
    CONTAINER=""
    while IFS=$'\t' read -r kind a b; do
        case "${kind}" in
            IMAGE) CONTAINER="${a}" ;;
            MOUNT) [[ "${a}" == *:* ]] && mounts+=("${a}") || mounts+=("${a}:${a}") ;;
            WRITABLE) writable=1 ;;
            ENV) [[ "${a}" == PATH ]] && continue
                 if [[ "${a}" == NEMO_GYM_EXTRA_ROOTS && -n "${inherited_nemo_gym_extra_roots}" ]]; then
                     b="${inherited_nemo_gym_extra_roots}${b:+:${b}}"
                 fi
                 export "${a}=${b}"; names+=("${a}")
                 [[ "${a}" == NEMO_GYM_EXTRA_ROOTS ]] && inherited_nemo_gym_extra_roots="${b}" ;;
        esac
    done < <(container_render | awk '
        function unquote(s) { gsub(/^[[:space:]]*"|"[[:space:]]*,?[[:space:]]*$/, "", s); return s }
        /^[[:space:]]*(#|$)/ { next }
        /^\[/ { section = $0; next }
        in_mounts && /^[[:space:]]*\]/ { in_mounts = 0; next }
        in_mounts { print "MOUNT\t" unquote($0); next }
        section == "" && /^image[[:space:]]*=/ { sub(/^[^=]*=/, ""); print "IMAGE\t" unquote($0); next }
        section == "" && /^mounts[[:space:]]*=[[:space:]]*\[/ { in_mounts = 1; next }
        section == "" && /^writable[[:space:]]*=[[:space:]]*true/ { print "WRITABLE"; next }
        section == "[env]" && /=/ {
            key = $0; sub(/[[:space:]]*=.*/, "", key); gsub(/^[[:space:]]+/, "", key)
            val = $0; sub(/^[^=]*=/, "", val)
            print "ENV\t" key "\t" unquote(val)
        }
    ')
    for kv in "${SITE_ENV[@]+"${SITE_ENV[@]}"}"; do
        if [[ "${kv%%=*}" == NEMO_GYM_EXTRA_ROOTS && -n "${inherited_nemo_gym_extra_roots}" ]]; then
            site_extra_roots="${kv#*=}"
            if [[ -z "${site_extra_roots}" || "${site_extra_roots}" == "${inherited_nemo_gym_extra_roots}" ]]; then
                kv="NEMO_GYM_EXTRA_ROOTS=${inherited_nemo_gym_extra_roots}"
            else
                kv="NEMO_GYM_EXTRA_ROOTS=${inherited_nemo_gym_extra_roots}:${site_extra_roots}"
            fi
        fi
        export "${kv}"
        if [[ "${kv%%=*}" == NEMO_GYM_EXTRA_ROOTS ]]; then
            inherited_nemo_gym_extra_roots="${NEMO_GYM_EXTRA_ROOTS}"
            duplicate=0
            for name in "${names[@]}"; do
                [[ "${name}" == NEMO_GYM_EXTRA_ROOTS ]] && duplicate=1
            done
            (( duplicate )) || names+=(NEMO_GYM_EXTRA_ROOTS)
        else
            names+=("${kv%%=*}")
        fi
    done
    if [[ -n "${NEMO_GYM_EXTRA_ROOTS:-}" ]]; then
        local has_extra_roots=0 name
        for name in "${names[@]}"; do
            [[ "${name}" == NEMO_GYM_EXTRA_ROOTS ]] && has_extra_roots=1
        done
        (( has_extra_roots )) || names+=(NEMO_GYM_EXTRA_ROOTS)
    fi
    if [[ -n "${WANDB_BASE_URL:-}" ]]; then
        export WANDB_BASE_URL
        local has_wandb_base_url=0
        for name in "${names[@]}"; do
            [[ "${name}" == WANDB_BASE_URL ]] && has_wandb_base_url=1
        done
        (( has_wandb_base_url )) || names+=(WANDB_BASE_URL)
    fi
    if [[ -n "${IFGYM_JUDGE_ENV_ROOT:-}" ]]; then
        local judge_root root_path resolved_root
        local -a gym_roots=()
        [[ -n "${IFGYM_NEMO_RL_DIR:-}" ]] || {
            echo "ERROR: IFGYM_NEMO_RL_DIR is required to validate judge env roots." >&2
            return 1
        }
        judge_root="$(realpath -m -- "${IFGYM_JUDGE_ENV_ROOT}")"
        IFS=: read -r -a gym_roots <<< "${NEMO_GYM_EXTRA_ROOTS:-}"
        for root_path in "${gym_roots[@]}"; do
            [[ -n "${root_path}" ]] || continue
            [[ "${root_path}" == /* ]] || root_path="${IFGYM_NEMO_RL_DIR}/${root_path}"
            resolved_root="$(realpath -m -- "${root_path}")"
            [[ "${resolved_root}" == "${judge_root}" ]] && continue
            if [[ -f "${resolved_root}/env.yaml" ]]; then
                echo "ERROR: judge env root would hide existing Gym env.yaml: ${resolved_root}/env.yaml" >&2
                return 1
            fi
        done
        for root_path in "${IFGYM_NEMO_RL_DIR}" "${IFGYM_NEMO_RL_DIR}/3rdparty/Gym-workspace/Gym"; do
            resolved_root="$(realpath -m -- "${root_path}")"
            if [[ -f "${resolved_root}/env.yaml" ]]; then
                echo "ERROR: judge env root would hide existing Gym env.yaml: ${resolved_root}/env.yaml" >&2
                return 1
            fi
        done
    fi
    [[ -n "${CONTAINER}" ]] || { echo "ERROR: no image in ${CONTAINER_SPEC}" >&2; return 1; }
    MOUNTS="$(IFS=,; echo "${mounts[*]-}")"
    PYXIS_EXTRA_ARGS=""
    (( writable )) && PYXIS_EXTRA_ARGS+=" --container-writable"
    (( ${#names[@]} )) && PYXIS_EXTRA_ARGS+=" --container-env=$(IFS=,; echo "${names[*]}")"
    PYXIS_EXTRA_ARGS="${PYXIS_EXTRA_ARGS# }"
    export CONTAINER MOUNTS PYXIS_EXTRA_ARGS
}
