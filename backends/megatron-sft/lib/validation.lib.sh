# shellcheck shell=bash
# Sourced by sft-chonk.sh, sft-kda-9.3b.sh and sft-kda-1.5b-smoke.sh: validation settings (README.md, "Validation").
[[ "${BASH_SOURCE[0]}" != "$0" ]] || { echo "ERROR: ${BASH_SOURCE[0]##*/} is sourced by the SFT launchers, not run" >&2; exit 1; }
#
# configure_validation   reads VALIDATION_MODE, VALID_PCT, VALID_DATA_PREFIXES, VALID_DATA_NAMES,
#                        VALID_DATA_WEIGHTS, EVAL_ITERS and EVAL_INTERVAL. Sets VALIDATION_MODE,
#                        VALID_PCT, EVAL_ITERS, EVAL_INTERVAL, SPLIT and the arrays VALID_PREFIXES,
#                        VALID_NAMES and VALID_WEIGHTS.
# build_data_args        sets DATA_ARGS from DATA_PATH_LIST and the settings above.
# describe_validation    prints the settings for the launch summary and, in separate mode, the data
#                        behind each reported loss.

# $1 = 1 for a run that must not evaluate (kernel warm-up).
configure_validation() {
    local never=${1:-0} name
    VALID_PREFIXES=() VALID_NAMES=() VALID_WEIGHTS=()
    VALID_PCT=${VALID_PCT:-0}
    [[ "$VALID_PCT" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "ERROR: VALID_PCT must be a number (got '$VALID_PCT')"; exit 1; }
    VALID_PCT=$(awk -v v="$VALID_PCT" 'BEGIN { printf "%g", v }')   # 0.0 and 00 mean 0
    # Blank lines in the list are not prefixes.
    mapfile -t VALID_PREFIXES < <(grep -v '^[[:space:]]*$' <<< "${VALID_DATA_PREFIXES:-}" || true)

    # Separate full validation is the default wherever validation data exists.
    if [ "$never" = 1 ]; then
        VALIDATION_MODE=off
    elif (( ${#VALID_PREFIXES[@]} )) || [ "$VALID_PCT" != 0 ]; then
        VALIDATION_MODE=${VALIDATION_MODE:-separate}
    else
        VALIDATION_MODE=${VALIDATION_MODE:-off}
    fi
    case "$VALIDATION_MODE" in
        off)
            # Ignore validation data and its options, so one exported recipe serves warm-ups too.
            VALID_PCT=0 VALID_PREFIXES=() ;;
        separate|pooled|sampled)
            (( ${#VALID_PREFIXES[@]} )) || [ "$VALID_PCT" != 0 ] \
                || { echo "ERROR: VALIDATION_MODE=$VALIDATION_MODE needs VALID_DATA_PREFIXES or VALID_PCT"; exit 1; }
            ! (( ${#VALID_PREFIXES[@]} )) || [ "$VALID_PCT" = 0 ] \
                || { echo "ERROR: set VALID_DATA_PREFIXES or VALID_PCT, not both"; exit 1; }
            read -r -d '' -a VALID_NAMES <<< "${VALID_DATA_NAMES:-}" || true
            read -r -d '' -a VALID_WEIGHTS <<< "${VALID_DATA_WEIGHTS:-}" || true ;;
        *) echo "ERROR: VALIDATION_MODE must be separate, pooled, sampled or off (got '$VALIDATION_MODE')"; exit 1 ;;
    esac

    if (( ${#VALID_WEIGHTS[@]} )); then
        [ "$VALIDATION_MODE" = sampled ] && (( ${#VALID_PREFIXES[@]} )) \
            || { echo "ERROR: VALID_DATA_WEIGHTS needs VALIDATION_MODE=sampled and VALID_DATA_PREFIXES"; exit 1; }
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
        EVAL_INTERVAL=${EVAL_INTERVAL:-100000}   # larger than any run: evaluation never fires, but it must be a number
    else
        EVAL_ITERS=${EVAL_ITERS:-8}              # batches of GBS per sampled evaluation; full modes read whole sets
        EVAL_INTERVAL=${EVAL_INTERVAL:-500}
    fi
    SPLIT=$(awk -v v="$VALID_PCT" 'BEGIN { printf "%g,%g,0", 100 - v, v }')
}

# Needs DATA_PATH_LIST. Above 256 training prefixes an argument file replaces the command line.
build_data_args() {
    local i p set_count=0
    if (( ${#VALID_PREFIXES[@]} )); then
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
        # With VALID_PCT every training source holds out one set, in the order of the training prefixes.
        (( ${#VALID_NAMES[@]} == set_count )) \
            || { echo "ERROR: VALID_DATA_NAMES needs one name per validation set (got ${#VALID_NAMES[@]} for $set_count)"; exit 1; }
        DATA_ARGS+=(--validation-set-names "${VALID_NAMES[@]}")
    fi
}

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
    # The trainer pairs names with sets by position only. Show every named pairing it will log.
    for i in "${!sets[@]}"; do
        if (( ! ${#VALID_NAMES[@]} && i == unnamed_shown )); then
            echo "           ... and $(( ${#sets[@]} - unnamed_shown )) more, numbered in this order"; break
        fi
        echo "           validation-${VALID_NAMES[i]:-$i} = ${sets[i]}"
    done
}
