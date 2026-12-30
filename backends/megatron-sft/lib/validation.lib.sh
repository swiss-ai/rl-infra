# shellcheck shell=bash
# Validation helpers sourced by backends/megatron-sft/job/train.sbatch.
#   configure_validation  parses VALIDATION_MODE, VALID_ROOT/VALID_DATA_ROOT, VALID_PCT,
#                         VALID_DATA_PREFIXES/NAMES/WEIGHTS, EVAL_ITERS and EVAL_INTERVAL
#                         into validated settings and SPLIT.
#   build_data_args       populates DATA_ARGS from DATA_PATH_LIST and the validation settings.
#   describe_validation   formats the validation summary and per-set loss mapping for logs.
[[ "${BASH_SOURCE[0]}" != "$0" ]] || { echo "ERROR: ${BASH_SOURCE[0]##*/} is sourced by train.sbatch, not run" >&2; exit 1; }

# --- Resolve and validate validation settings ---
# $1 = 1 disables validation regardless of env vars (e.g. kernel warm-up).
configure_validation() {
    local never=${1:-0} name p
    VALID_PREFIXES=() VALID_NAMES=() VALID_WEIGHTS=()
    VALID_PCT=${VALID_PCT:-0}
    VALID_ROOT=${VALID_ROOT:-${VALID_DATA_ROOT:-}}
    [[ "$VALID_PCT" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "ERROR: VALID_PCT must be a number (got '$VALID_PCT')"; exit 1; }
    VALID_PCT=$(awk -v v="$VALID_PCT" 'BEGIN { printf "%g", v }')
    mapfile -t VALID_PREFIXES < <(grep -v '^[[:space:]]*$' <<< "${VALID_DATA_PREFIXES:-}" || true)

    # Auto-discover named validation prefixes under VALID_ROOT when no explicit prefix list was given
    # (e.g. validation.root: mix from a parts mix; delayed until job start so pipelined mix jobs work).
    if [ "$never" != 1 ] && [ "${VALIDATION_MODE:-}" != off ] && (( ! ${#VALID_PREFIXES[@]} )) && [ -n "$VALID_ROOT" ]; then
        [ -d "$VALID_ROOT" ] || { echo "ERROR: VALID_ROOT not found: $VALID_ROOT"; exit 1; }
        mapfile -t VALID_PREFIXES < <(find -L "$VALID_ROOT" -maxdepth 1 -type f -name '*.bin' ! -name '*.loss_weights.bin' | sed -E 's/\.bin$//' | LC_ALL=C sort -u)
        (( ${#VALID_PREFIXES[@]} )) || { echo "ERROR: no <name>.bin under VALID_ROOT=$VALID_ROOT"; exit 1; }
        if [ -z "${VALID_DATA_NAMES:-}" ] && { [ -z "${VALIDATION_MODE:-}" ] || [ "$VALIDATION_MODE" = separate ]; }; then
            for p in "${VALID_PREFIXES[@]}"; do
                VALID_NAMES+=("$(basename "$p")")
            done
        fi
    fi

    if [ "$never" = 1 ]; then
        VALIDATION_MODE=off
    elif (( ${#VALID_PREFIXES[@]} )) || [ "$VALID_PCT" != 0 ]; then
        VALIDATION_MODE=${VALIDATION_MODE:-separate}
    else
        VALIDATION_MODE=${VALIDATION_MODE:-off}
    fi
    case "$VALIDATION_MODE" in
        off)
            VALID_PCT=0 VALID_PREFIXES=() VALID_NAMES=() ;;
        separate|pooled|sampled)
            (( ${#VALID_PREFIXES[@]} )) || [ "$VALID_PCT" != 0 ] \
                || { echo "ERROR: VALIDATION_MODE=$VALIDATION_MODE needs VALID_DATA_PREFIXES, VALID_ROOT or VALID_PCT"; exit 1; }
            ! (( ${#VALID_PREFIXES[@]} )) || [ "$VALID_PCT" = 0 ] \
                || { echo "ERROR: set VALID_DATA_PREFIXES/VALID_ROOT or VALID_PCT, not both"; exit 1; }
            if [ -n "${VALID_DATA_NAMES:-}" ]; then
                read -r -d '' -a VALID_NAMES <<< "${VALID_DATA_NAMES}" || true
            elif [ "$VALIDATION_MODE" != separate ]; then
                VALID_NAMES=()
            fi
            read -r -d '' -a VALID_WEIGHTS <<< "${VALID_DATA_WEIGHTS:-}" || true ;;
        *) echo "ERROR: VALIDATION_MODE must be separate, pooled, sampled or off (got '$VALIDATION_MODE')"; exit 1 ;;
    esac

    if (( ${#VALID_WEIGHTS[@]} )); then
        if [ "$VALIDATION_MODE" != sampled ] || (( ! ${#VALID_PREFIXES[@]} )); then
            echo "ERROR: VALID_DATA_WEIGHTS needs VALIDATION_MODE=sampled and VALID_DATA_PREFIXES"; exit 1
        fi
        (( ${#VALID_WEIGHTS[@]} == ${#VALID_PREFIXES[@]} )) \
            || { echo "ERROR: VALID_DATA_WEIGHTS needs one weight per prefix (got ${#VALID_WEIGHTS[@]} for ${#VALID_PREFIXES[@]})"; exit 1; }
    fi
    if (( ${#VALID_NAMES[@]} )); then
        [ "$VALIDATION_MODE" = separate ] || { echo "ERROR: VALID_DATA_NAMES needs VALIDATION_MODE=separate"; exit 1; }
        for name in "${VALID_NAMES[@]}"; do
            [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]] \
                || { echo "ERROR: VALID_DATA_NAMES may only hold letters, digits, '.', '_' and '-' (got '$name')"; exit 1; }
        done
        [ "$(printf '%s\n' "${VALID_NAMES[@]}" | sort -u | wc -l)" -eq ${#VALID_NAMES[@]} ] \
            || { echo "ERROR: VALID_DATA_NAMES must be unique"; exit 1; }
    fi

    if [ "$VALIDATION_MODE" = off ]; then
        EVAL_ITERS=0
        EVAL_INTERVAL=${EVAL_INTERVAL:-100000}   # Megatron requires a number even when evaluation is disabled
    else
        EVAL_ITERS=${EVAL_ITERS:-8}
        EVAL_INTERVAL=${EVAL_INTERVAL:-500}
    fi
    SPLIT=$(awk -v v="$VALID_PCT" 'BEGIN { printf "%g,%g,0", 100 - v, v }')
}

# --- Build Megatron data arguments ---
# Without separate validation prefixes, use a file above 256 training prefixes to avoid argv limits.
build_data_args() {
    local i p set_count=0
    if (( ${#VALID_PREFIXES[@]} )); then
        [ ${#DATA_PATH_LIST[@]} -le 256 ] || { echo "ERROR: explicit validation sets take at most 256 training prefixes (--train-data-path)"; exit 1; }
        DATA_ARGS=(--train-data-path "${DATA_PATH_LIST[@]}" --valid-data-path)
        for i in "${!VALID_PREFIXES[@]}"; do
            p=${VALID_PREFIXES[i]}
            [[ -n "$p" && -s "$p.bin" && -s "$p.idx" ]] || { echo "ERROR: missing validation bin/idx for '$p'"; exit 1; }
            if (( ${#VALID_WEIGHTS[@]} )); then DATA_ARGS+=("${VALID_WEIGHTS[i]}"); fi
            DATA_ARGS+=("$p")
        done
        set_count=${#VALID_PREFIXES[@]}
    elif [ ${#DATA_PATH_LIST[@]} -gt 256 ]; then
        DATA_ARGS_FILE=$DATASET_CACHE_DIR/sft_data_paths-${SLURM_JOB_ID:-local}.txt
        [ -n "${DRY_RUN:-}" ] && DATA_ARGS_FILE=$TMPDIR/sft_data_paths-dry.txt
        mkdir -p "$(dirname "$DATA_ARGS_FILE")"
        printf '%s\n' "${DATA_PATH_LIST[@]}" > "$DATA_ARGS_FILE"
        DATA_ARGS=(--data-args-path "$DATA_ARGS_FILE" --split "$SPLIT")
        set_count=${#DATA_PATH_LIST[@]}
    elif [ "$VALID_PCT" != 0 ]; then
        DATA_ARGS=(--data-path "${DATA_PATH_LIST[@]}" --split "$SPLIT")
        set_count=${#DATA_PATH_LIST[@]}
    else
        DATA_ARGS=(--train-data-path "${DATA_PATH_LIST[@]}")
    fi

    case "$VALIDATION_MODE" in
        separate) DATA_ARGS+=(--full-validation --multiple-validation-sets) ;;
        pooled)   DATA_ARGS+=(--full-validation) ;;
    esac
    if (( ${#VALID_NAMES[@]} )); then
        # Validation set names pair with sets in argument order.
        (( ${#VALID_NAMES[@]} == set_count )) \
            || { echo "ERROR: VALID_DATA_NAMES needs one name per validation set (got ${#VALID_NAMES[@]} for $set_count)"; exit 1; }
        DATA_ARGS+=(--validation-set-names "${VALID_NAMES[@]}")
    fi
}

# --- Format validation details for the run summary ---
describe_validation() {
    local -a sets=("${VALID_PREFIXES[@]}")
    local i unnamed_shown=12
    case "$VALIDATION_MODE" in
        off) echo "off"; return ;;
        sampled) printf '%s' "sampled, $EVAL_ITERS batches" ;;
        *) printf '%s' "$VALIDATION_MODE, full pass" ;;
    esac
    if (( ${#sets[@]} )); then
        printf '%s' " over ${#sets[@]} validation prefix(es)"
    else
        sets=("${DATA_PATH_LIST[@]}")
        printf '%s' " over a $VALID_PCT% holdout of each source"
    fi
    echo " every $EVAL_INTERVAL steps"
    [ "$VALIDATION_MODE" = separate ] || return 0
    # Names pair with sets by position; show the pairings the trainer will log.
    for i in "${!sets[@]}"; do
        if (( ! ${#VALID_NAMES[@]} && i == unnamed_shown )); then
            echo "           ... and $(( ${#sets[@]} - unnamed_shown )) more, numbered in this order"; break
        fi
        echo "           validation-${VALID_NAMES[i]:-$i} = ${sets[i]}"
    done
}
