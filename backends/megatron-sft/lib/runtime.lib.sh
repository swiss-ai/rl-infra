# shellcheck shell=bash
# Runtime helpers sourced by backends/megatron-sft/job/train.sbatch.
# Owns the multi-node libfabric strtok TLS shim (configure_strtok_shim, build_strtok_shim),
# node-local Triton and DeepGEMM cache seeding (triton_warm_seed, dg_kernel_complete,
# dg_cache_seed), run lineage and Slurm time parsing (record_lineage, slurm_time_mins),
# and the unified launch/job summary banner (print_run_summary).
[[ "${BASH_SOURCE[0]}" != "$0" ]] || { echo "ERROR: ${BASH_SOURCE[0]##*/} is sourced by train.sbatch, not run" >&2; exit 1; }

# Libfabric 2.6.0 calls non-reentrant strtok concurrently during multi-node CXI setup.
configure_strtok_shim() {
    local container_image strtok_tag
    STRTOK_SHIM=${STRTOK_SHIM:-1}
    case "$STRTOK_SHIM" in 0|1) ;; *) echo "ERROR: STRTOK_SHIM must be 0 or 1 (got '$STRTOK_SHIM')"; return 1 ;; esac
    container_image=$(sed -n 's/^image *= *"\([^"]*\)".*/\1/p' "$CONTAINER_ENV" | head -1)
    strtok_tag=
    STRTOK_SO=
    if [ "$STRTOK_SHIM" = 1 ] && [ "${SLURM_NNODES:-${NODES:-1}}" -gt 1 ]; then
        strtok_tag=$(basename "$CONTAINER_ENV" .toml)-$(printf '%s' "${container_image:-$CONTAINER_ENV}" | md5sum | cut -c1-8)
        STRTOK_SO=${FIX_DIR:-$CACHE_DIR/image-fixes/$strtok_tag}/libstrtok_tls.so
    fi
    # PRELOAD_ENV is consumed by train.sbatch when assembling IN_CONTAINER.
    # shellcheck disable=SC2034
    PRELOAD_ENV=
    if [ -n "$STRTOK_SO" ]; then
        # shellcheck disable=SC2034
        PRELOAD_ENV="export LD_PRELOAD=${STRTOK_SO@Q}\${LD_PRELOAD:+:\$LD_PRELOAD}"$'\n'
    fi
}

# Build libstrtok_tls.so atomically once per image hash inside the container.
build_strtok_shim() {
    local so=${1:-} tmp
    if [ -z "$so" ] || [ -f "$so" ]; then return 0; fi
    mkdir -p "$(dirname "$so")" || return 1
    tmp=$(mktemp "$so.XXXXXXXX") || return 1
    if printf '%s\n' '#define _GNU_SOURCE' '#include <string.h>' 'static __thread char *strtok_tls_save;' \
        'char *strtok(char *s, const char *delim) { return strtok_r(s, delim, &strtok_tls_save); }' \
        | gcc -O2 -shared -fPIC -x c -o "$tmp" - && mv "$tmp" "$so"; then
        return 0
    fi
    rm -f "$tmp"
    echo "ERROR: building $so failed"
    return 1
}

# Local rank 0 seeds an opt-in read-only Triton archive into node-local cache; other ranks wait.
triton_warm_seed() {
    local dest=$1 tar_path=$2 stamp=$1/.triton_warm_done staging
    [ -f "$tar_path" ] || { echo "[triton-warm] no archive at $tar_path -- cold start (will JIT)" >&2; mkdir -p "$dest"; return 0; }
    if [ "${SLURM_LOCALID:-0}" = 0 ]; then
        if [ ! -f "$stamp" ]; then
            mkdir -p "$(dirname "$dest")" || return 1
            staging=$(mktemp -d "$dest.staging.XXXXXXXX") || return 1
            if ! tar -xf "$tar_path" -C "$staging"; then
                echo "ERROR: could not seed $dest from $tar_path" >&2
                rm -rf "$staging"
                return 1
            fi
            # Rebase Triton group paths to the receiving cache, preserving native keys.
            python3 - "$staging" "$dest" <<'PY' || { rm -rf "$staging"; return 1; }
import json
import sys
from pathlib import Path

staging, dest = map(Path, sys.argv[1:])
dest = dest.resolve()
for path in staging.glob("*/__grp__*"):
    group = json.loads(path.read_text())
    group["child_paths"] = {name: str(dest / path.parent.name / Path(child).name)
                            for name, child in group["child_paths"].items()}
    path.write_text(json.dumps(group))
PY
            rm -f "$staging/.triton_warm_done" || return 1
            if ! mv -T "$staging" "$dest" 2>/dev/null; then
                if ! { mkdir -p "$dest" && cp -a "$staging/." "$dest/"; }; then
                    echo "ERROR: could not finish seeding $dest" >&2
                    rm -rf "$staging"
                    return 1
                fi
                rm -rf "$staging"
            fi
            : > "$stamp" || return 1
            echo "[triton-warm] seeded $dest from $(basename "$tar_path")" >&2
        fi
    else
        for _ in $(seq 1 900); do [ -f "$stamp" ] && break; sleep 1; done
        [ -f "$stamp" ] || { echo "ERROR: localid=$SLURM_LOCALID timed out waiting for $stamp" >&2; return 1; }
    fi
    mkdir -p "$dest"
}

dg_kernel_complete() { [ -f "$1/kernel.cu" ] && [ -f "$1/kernel.cubin" ]; }

# Local rank 0 seeds complete DeepGEMM kernels from a read-only store; other ranks wait.
dg_cache_seed() {
    local dest=$1/cache store=$2 stamp=$1/.dg_seed_done k
    [ -d "$store" ] || { echo "[deep-gemm] no store at $store -- cold start" >&2; mkdir -p "$dest"; return 0; }
    if [ "${SLURM_LOCALID:-0}" = 0 ]; then
        mkdir -p "$dest"
        for k in "$store"/kernel.*; do
            if ! dg_kernel_complete "$k" || [ -e "$dest/${k##*/}" ]; then continue; fi
            if cp -a "$k" "$dest/.${k##*/}" 2>/dev/null; then
                if ! mv -T "$dest/.${k##*/}" "$dest/${k##*/}" 2>/dev/null; then
                    [ -e "$dest/${k##*/}" ] || mv "$dest/.${k##*/}" "$dest/${k##*/}" 2>/dev/null || true
                fi
            fi
            rm -rf "$dest/.${k##*/}"
        done
        echo "[deep-gemm] seeded $dest from $store ($(find "$dest" -mindepth 1 -maxdepth 1 -name 'kernel.*' | wc -l) kernels)" >&2
        : > "$stamp"
    else
        for _ in $(seq 1 300); do [ -f "$stamp" ] && break; sleep 1; done
        [ -f "$stamp" ] || echo "[deep-gemm] localid=$SLURM_LOCALID timed out waiting for the seed -- proceeding" >&2
    fi
}

# Append job provenance to lineage.tsv, warn on trainer/image drift across resumes, and set WANDB_NOTES.
record_lineage() {
    local dir=${CONF_DIR:-$CKPT_DIR} lineage image image_sha start_iter=0 rl_dir rl_sha meg_sha meg_short prev row t=$'\t'
    mkdir -p "$dir"
    lineage=$dir/lineage.tsv
    image=$(sed -n 's/^image *= *"\([^"]*\)".*/\1/p' "$CONTAINER_ENV" | head -1)
    image_sha=$(cut -c1-16 "$image.sha256" 2>/dev/null || echo none)
    if [ -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
        start_iter=$(tr -dc '0-9' < "$CKPT_DIR/latest_checkpointed_iteration.txt")
        start_iter=${start_iter:-0}
    fi
    rl_dir=${RL_INFRA_DIR:-$BACKEND_DIR/../..}
    rl_sha=$(git -C "$rl_dir" rev-parse --short HEAD 2>/dev/null || echo unknown)
    [ "$rl_sha" = unknown ] || git -C "$rl_dir" diff --quiet HEAD 2>/dev/null || rl_sha+="-dirty"
    meg_sha=$(git -C "$MEGATRON_LM_DIR" rev-parse HEAD 2>/dev/null || echo unknown)
    [ "$meg_sha" = unknown ] || git -C "$MEGATRON_LM_DIR" diff --quiet HEAD 2>/dev/null || meg_sha+="-dirty"
    [ -f "$lineage" ] || printf 'date\tjob\tstart_iter\trl_infra_sha\tmegatron_sha\tcontainer_env\timage\timage_sha256\n' > "$lineage"
    prev=$(tail -n +2 "$lineage" | tail -1)
    row="$(date +%FT%T)$t${SLURM_JOB_ID:-interactive}$t$start_iter$t$rl_sha$t$meg_sha$t$CONTAINER_ENV$t$image$t$image_sha"
    if [ -n "$prev" ]; then
        [ "$(cut -f5 <<<"$prev")" = "$meg_sha" ] || echo "NOTE:      megatron_sha changed since job $(cut -f2 <<<"$prev"): $(cut -f5 <<<"$prev") -> $meg_sha"
        [ "$(cut -f7 <<<"$prev")" = "$image" ]   || echo "NOTE:      image changed since job $(cut -f2 <<<"$prev"): $(cut -f7 <<<"$prev") -> $image"
    fi
    printf '%s\n' "$row" >> "$lineage"
    meg_short=${meg_sha%-dirty}; meg_short=${meg_short:0:9}${meg_sha#"$meg_short"}
    export WANDB_NOTES="${WANDB_NOTES:-rl-infra $rl_sha megatron $meg_short image $(basename "${image:-none}")}"
}

# Parse Slurm time (MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS) into whole minutes.
slurm_time_mins() {
    local t="$1" d=0 h=0 m=0 s=0 a="" b="" c=""
    if [[ "$t" == *-* ]]; then
        d="${t%%-*}"; t="${t#*-}"
        IFS=: read -r h m s <<< "$t"
        m="${m:-0}"; s="${s:-0}"
    else
        IFS=: read -r a b c <<< "$t"
        if [[ -n "$c" ]]; then h="$a"; m="$b"; s="$c"
        elif [[ -n "$b" ]]; then m="$a"; s="$b"
        else m="$a"
        fi
    fi
    [[ "$d" =~ ^[0-9]+$ && "$h" =~ ^[0-9]+$ && "$m" =~ ^[0-9]+$ && "$s" =~ ^[0-9]+$ ]] \
        || { echo "ERROR: invalid Slurm time '$1'" >&2; return 1; }
    echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m + 10#$s / 60 ))
}

# Print the unified summary banner for DRY_RUN ("dry") or a live Slurm job ("run").
print_run_summary() {
    local mode=${1:-run}
    if [ "$mode" = run ]; then
        echo "EXP_NAME:  $EXP_NAME"
        echo "CKPT_DIR:  $CKPT_DIR"
        echo "MEGATRON:  $MEGATRON_LM_DIR @ $(git -C "$MEGATRON_LM_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
        echo "CONTAINER: $CONTAINER_ENV"
    fi
    echo "DATA:      ${#DATA_PATH_LIST[@]} prefix(es) under $SFT_DATA_ROOT (glob ${SFT_DATA_GLOB}, depth ${SFT_DATA_DEPTH})"
    echo "LOSSMASK:  $LOSS_MASK"
    (( ! ${#DATASET_LOSS_GROUP_DESCS[@]} )) || describe_dataset_loss_groups
    echo "VALIDATE:  $(describe_validation)"
    echo "LR:        ${LR_SCHEDULE:-cosine}: LR $LR, matrices $MLR, gains $GAINS_LR, min $MIN_LR${ROUTER_LR:+, router $ROUTER_LR}, warm-up $LR_WARMUP_FRACTION"
    [ "${EVAL_ONLY:-0}" = 0 ] || echo "EVAL_ONLY: validation once, no training"
    echo "LOAD:      $RESUME_FROM"
    [ "$NO_SAVE" = 0 ] || echo "SAVE:      off (NO_SAVE=1)"
    echo "PARALLEL:  ${SLURM_NNODES:-${NODES:-?}} nodes (${SLURM_NTASKS:-$GPUS} GPUs) | TP$TP PP$PP EP$EP CP$CP -> DP=$DP | MBS$MBS GBS$GBS x $EPOCHS epoch(s)"
    [ -z "$PP_LAYOUT" ] || [ "$PP" -le 1 ] || echo "PP_LAYOUT: $PP_LAYOUT"
    echo "RUNTIME:   CKPT_STAGING=$CKPT_STAGING | STRTOK_SHIM=$STRTOK_SHIM${STRTOK_SO:+ ($STRTOK_SO)} | JITCACHE_LOCAL=$JITCACHE_LOCAL DG_CACHE_LOCAL=$DG_CACHE_LOCAL | HANG_CATCHER=$HANG_CATCHER"
    echo "KDA:       ${KDA_LEVERS:-(none)}"
    if [ "$mode" = run ]; then
        echo "CMD:       python3 pretrain_gpt.py ${MEGATRON_ARGS[*]@Q}"
    fi
}
