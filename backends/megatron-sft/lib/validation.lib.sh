# shellcheck shell=bash
# Validation and dataset-loss-group helpers sourced by backends/megatron-sft/job/train.sbatch.
#   configure_validation         parses VALIDATION_MODE, VALID_ROOT/VALID_DATA_ROOT, VALID_PCT,
#                                VALID_DATA_PREFIXES/NAMES/WEIGHTS, EVAL_ITERS and EVAL_INTERVAL
#                                into validated settings and SPLIT.
#   build_data_args              populates DATA_ARGS from DATA_PATH_LIST and the validation settings.
#   describe_validation          formats the validation summary and per-set loss mapping for logs.
#   resolve_dataset_loss_groups  resolves DATASET_LOSS_GROUPS (numeric indices, glob:<pattern>,
#                                all, or rest) against DATA_PATH_LIST into DATASET_LOSS_GROUP_ARGS.
#   describe_dataset_loss_groups formats resolved dataset-loss-group mappings for logs.
[[ "${BASH_SOURCE[0]}" != "$0" ]] || { echo "ERROR: ${BASH_SOURCE[0]##*/} is sourced by train.sbatch, not run" >&2; exit 1; }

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
    # (e.g. validation.root: mix from an NTP parts mix; delayed until job start so pipelined mix jobs work).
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

# Above 256 training prefixes, pass paths via --data-args-path to avoid argv limits.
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

# Compress sorted, unique integer indices into compact comma/range notation (e.g. 0,1,3-11).
_compress_index_ranges() {
    local lo="" hi="" idx out=""
    for idx in "$@"; do
        if [ -z "$lo" ]; then
            lo=$idx; hi=$idx
        elif [ "$idx" -eq $(( hi + 1 )) ]; then
            hi=$idx
        else
            out+="${out:+,}$( [ "$lo" -eq "$hi" ] && echo "$lo" || echo "$lo-$hi" )"
            lo=$idx; hi=$idx
        fi
    done
    [ -z "$lo" ] || out+="${out:+,}$( [ "$lo" -eq "$hi" ] && echo "$lo" || echo "$lo-$hi" )"
    printf '%s' "$out"
}

# Resolve DATASET_LOSS_GROUPS entries (NAME=SPEC) against sorted DATA_PATH_LIST into
# Megatron's --log-dataset-loss-groups numeric format (DATASET_LOSS_GROUP_ARGS).
# Supported SPEC forms:
#   - numeric indices/ranges: e.g. 0,2-5
#   - glob:<pat>[,<pat>...]:  basename or SFT_DATA_ROOT-relative glob match (e.g. glob:documents__*)
#   - all:                    every training prefix (0..N-1)
#   - rest:                   all prefixes not claimed by earlier groups
resolve_dataset_loss_groups() {
    local n=${#DATA_PATH_LIST[@]} i entry name spec pat tok a b base rel
    local seen_names=" " compressed=""
    local -a raw_entries=() claimed=() matched=() pats=() toks=() matched_flag=()
    DATASET_LOSS_GROUP_ARGS=()
    DATASET_LOSS_GROUP_DESCS=()
    [ -n "${DATASET_LOSS_GROUPS:-}" ] || return 0
    (( n > 0 )) || { echo "ERROR: DATASET_LOSS_GROUPS requires at least one training prefix"; exit 1; }

    for (( i = 0; i < n; i++ )); do claimed[i]=0; done
    read -r -d '' -a raw_entries <<< "${DATASET_LOSS_GROUPS}" || true

    for entry in "${raw_entries[@]}"; do
        [[ "$entry" == *=* ]] || { echo "ERROR: DATASET_LOSS_GROUPS entry '$entry' must be NAME=SPEC"; exit 1; }
        name=${entry%%=*}
        spec=${entry#*=}
        [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
            || { echo "ERROR: DATASET_LOSS_GROUPS name '$name' must start with a letter/digit and contain only letters, digits, '.', '_' and '-'"; exit 1; }
        [ "$name" != full ] || { echo "ERROR: DATASET_LOSS_GROUPS name 'full' is reserved by Megatron"; exit 1; }
        [[ "$seen_names" != *" $name "* ]] \
            || { echo "ERROR: duplicate DATASET_LOSS_GROUPS name '$name'"; exit 1; }
        seen_names+="$name "
        [ -n "$spec" ] || { echo "ERROR: DATASET_LOSS_GROUPS '$name' has an empty spec"; exit 1; }

        matched=()
        for (( i = 0; i < n; i++ )); do matched_flag[i]=0; done

        if [ "$spec" = all ]; then
            for (( i = 0; i < n; i++ )); do matched_flag[i]=1; done
        elif [ "$spec" = rest ]; then
            for (( i = 0; i < n; i++ )); do
                [ "${claimed[i]}" = 0 ] && matched_flag[i]=1
            done
        elif [[ "$spec" == glob:* ]]; then
            local raw_pats=${spec#glob:}
            [[ -n "$raw_pats" && "$raw_pats" != ,* && "$raw_pats" != *, && "$raw_pats" != *,,* ]] \
                || { echo "ERROR: empty or malformed pattern in DATASET_LOSS_GROUPS '$entry'"; exit 1; }
            IFS=, read -r -a pats <<< "$raw_pats"
            for (( i = 0; i < n; i++ )); do
                base=$(basename "${DATA_PATH_LIST[i]}")
                rel=${DATA_PATH_LIST[i]#"${SFT_DATA_ROOT%/}/"}
                for pat in "${pats[@]}"; do
                    [ -n "$pat" ] || { echo "ERROR: empty pattern in DATASET_LOSS_GROUPS '$entry'"; exit 1; }
                    # shellcheck disable=SC2053
                    if [[ "$base" == $pat || "$rel" == $pat ]]; then
                        matched_flag[i]=1
                        break
                    fi
                done
            done
        elif [[ "$spec" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
            IFS=, read -r -a toks <<< "$spec"
            for tok in "${toks[@]}"; do
                if [[ "$tok" == *-* ]]; then
                    a=${tok%-*}; b=${tok#*-}
                    (( 10#$a <= 10#$b )) || { echo "ERROR: invalid range '$tok' in DATASET_LOSS_GROUPS '$entry'"; exit 1; }
                    (( 10#$b < n )) || { echo "ERROR: index $b out of bounds for $n prefixes in DATASET_LOSS_GROUPS '$entry'"; exit 1; }
                    for (( i = 10#$a; i <= 10#$b; i++ )); do matched_flag[i]=1; done
                else
                    (( 10#$tok < n )) || { echo "ERROR: index $tok out of bounds for $n prefixes in DATASET_LOSS_GROUPS '$entry'"; exit 1; }
                    matched_flag[10#$tok]=1
                fi
            done
        else
            echo "ERROR: invalid DATASET_LOSS_GROUPS spec '$entry' (use numeric indices/ranges, glob:<pattern>, all, or rest)"
            exit 1
        fi

        for (( i = 0; i < n; i++ )); do
            if [ "${matched_flag[i]}" = 1 ]; then
                matched+=("$i")
                claimed[i]=1
            fi
        done
        (( ${#matched[@]} > 0 )) || { echo "ERROR: DATASET_LOSS_GROUPS '$entry' matched 0 of $n training prefix(es)"; exit 1; }
        compressed=$(_compress_index_ranges "${matched[@]}")
        DATASET_LOSS_GROUP_ARGS+=("${name}=${compressed}")
        if [ "${#matched[@]}" -eq 1 ]; then
            DATASET_LOSS_GROUP_DESCS+=("${name}=${compressed} (1 prefix: ${DATA_PATH_LIST[matched[0]]#"${SFT_DATA_ROOT%/}/"})")
        else
            DATASET_LOSS_GROUP_DESCS+=("${name}=${compressed} (${#matched[@]} prefixes)")
        fi
    done
}

describe_dataset_loss_groups() {
    local d first=1
    for d in "${DATASET_LOSS_GROUP_DESCS[@]}"; do
        if [ "$first" = 1 ]; then
            echo "LOSSGRP:   $d"
            first=0
        else
            echo "           $d"
        fi
    done
}
