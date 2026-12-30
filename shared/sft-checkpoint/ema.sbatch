#!/bin/bash
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --no-requeue
# The EMA job of ema.sh (settings and recipe there): the saved iterations of CKPT in [EMA_START, EMA_END],
# every EMA_STRIDE-th counted back from the last selected (the last is always in), merged in order by merge.py
# with four workers (one per GPU).
set -euo pipefail

# --- Validate environment inputs and EMA parameters ---
for v in CKPT EMA_ALPHA EMA_OUT MERGE_DIR SFT_EDF; do
    [ -n "${!v:-}" ] || { echo "ERROR: $v is not set (submit with ema.sh)" >&2; exit 1; }
done
EMA_START="${EMA_START:-0}"
EMA_END="${EMA_END:-}"
EMA_STRIDE="${EMA_STRIDE:-1}"
EMA_FP32="${EMA_FP32:-0}"

[[ "${EMA_START}" =~ ^[0-9]+$ ]] || { echo "ERROR: invalid EMA_START '${EMA_START}'" >&2; exit 1; }
EMA_START=$((10#${EMA_START}))
if [ -n "${EMA_END}" ]; then
    [[ "${EMA_END}" =~ ^[0-9]+$ ]] || { echo "ERROR: invalid EMA_END '${EMA_END}'" >&2; exit 1; }
    EMA_END=$((10#${EMA_END}))
fi
[[ "${EMA_STRIDE}" =~ ^[0-9]+$ ]] || { echo "ERROR: invalid EMA_STRIDE '${EMA_STRIDE}'" >&2; exit 1; }
EMA_STRIDE=$((10#${EMA_STRIDE}))
(( EMA_STRIDE >= 1 )) || { echo "ERROR: EMA_STRIDE must be >= 1 (got '${EMA_STRIDE}')" >&2; exit 1; }
case "${EMA_FP32}" in 0|1) ;; *) echo "ERROR: EMA_FP32 must be 0 or 1 (got '${EMA_FP32}')" >&2; exit 1 ;; esac

# --- Select complete checkpoints within the EMA range ---
mapfile -t RAW_ITERS < <(find -L "$CKPT" -maxdepth 1 -type d -name 'iter_[0-9]*' -printf '%f\n' \
    | sed -nE 's/^iter_0*([0-9]+)$/\1/p' | sort -n)
ITERS=()
for it in "${RAW_ITERS[@]}"; do
    iter_dir="$CKPT/iter_$(printf %07d "$((10#$it))")"
    if [ -f "$iter_dir/common.pt" ]; then
        ITERS+=("$((10#$it))")
    else
        echo "WARNING: skipping incomplete checkpoint $iter_dir (no common.pt)" >&2
    fi
done

SEL=()
for (( i=${#ITERS[@]}-1, k=0; i>=0; i-- )); do
    if [ -n "${EMA_END}" ] && [ "${ITERS[$i]}" -gt "${EMA_END}" ]; then continue; fi
    [ "${ITERS[$i]}" -ge "${EMA_START}" ] || break
    (( k % EMA_STRIDE == 0 )) && SEL=("${ITERS[$i]}" "${SEL[@]}")
    (( k += 1 ))
done
[ ${#SEL[@]} -ge 2 ] || { echo "ERROR: ${#SEL[@]} complete checkpoint(s) of ${#ITERS[@]} under $CKPT in [${EMA_START}, ${EMA_END:-inf}]: nothing to average" >&2; exit 1; }

if [ -e "$EMA_OUT/latest_checkpointed_iteration.txt" ] || [ -e "$EMA_OUT/release" ] \
    || compgen -G "$EMA_OUT/iter_[0-9]*" >/dev/null 2>&1; then
    echo "ERROR: $EMA_OUT already holds checkpoint output; set EMA_OUT to a new folder" >&2
    exit 1
fi
mkdir -p "$EMA_OUT"

# --- Run distributed checkpoint EMA merge ---
# bf16 like the training weights, as the HF export and RL expect; EMA_FP32=1 keeps fp32 (to merge the merge again).
SAVE_DTYPE="--no-save-fp32"
DTYPE_LABEL="bf16"
if [ "$EMA_FP32" = 1 ]; then
    SAVE_DTYPE=""
    DTYPE_LABEL="fp32"
fi
echo "START $(date): EMA alpha $EMA_ALPHA (bias-corrected, ${DTYPE_LABEL}) of ${#SEL[@]} checkpoints: ${SEL[*]}"
echo "  $CKPT -> $EMA_OUT; merge.py $(git -C "$MERGE_DIR" rev-parse --short HEAD)"
MASTER_ADDR=$(hostname)
MASTER_PORT=$(( 20000 + ${SLURM_JOB_ID:-$$} % 20000 ))   # scontrol is not in the container
export MASTER_ADDR MASTER_PORT
EMA_TMPDIR="/tmp/${USER}-${SLURM_JOB_ID:-$$}-ema"
trap 'rm -rf "$EMA_TMPDIR"' EXIT

srun -lu --network=disable_rdzv_get --cpus-per-task "${SLURM_CPUS_PER_TASK:-64}" --environment="$SFT_EDF" bash -c "
    export PYTHONPATH=${MERGE_DIR@Q} TMPDIR=${EMA_TMPDIR@Q}
    export RANK=\$SLURM_PROCID WORLD_SIZE=\$SLURM_NTASKS LOCAL_RANK=\$SLURM_LOCALID
    mkdir -p \"\$TMPDIR\"
    cd ${MERGE_DIR@Q}
    python3 tools/checkpoint/merge.py --checkpoints ${CKPT@Q} --iterations ${SEL[*]} --method ema \
        --ema-alpha ${EMA_ALPHA@Q} --ema-bias-correction ${SAVE_DTYPE} --output ${EMA_OUT@Q}"

# --- Promote release output and write provenance metadata ---
# merge.py writes a release checkpoint; it becomes iter_<last merged iteration> with its tracker, like a training
# checkpoint (merge.py keeps the last source's iteration in common.pt), which the HF exporter's provenance check needs.
[ -d "$EMA_OUT/release" ] || { echo "ERROR: merge.py did not produce $EMA_OUT/release" >&2; exit 1; }
last=${SEL[$(( ${#SEL[@]} - 1 ))]}
target="$EMA_OUT/iter_$(printf %07d "$last")"
[ ! -e "$target" ] || { echo "ERROR: target $target already exists" >&2; exit 1; }
mv -T "$EMA_OUT/release" "$target"
printf '%s\n' "$last" > "$EMA_OUT/latest_checkpointed_iteration.txt.tmp"
mv "$EMA_OUT/latest_checkpointed_iteration.txt.tmp" "$EMA_OUT/latest_checkpointed_iteration.txt"

MERGE_SHA="$(git -C "$MERGE_DIR" rev-parse HEAD)"
python3 - "$EMA_OUT/ema_sources.json" "$CKPT" "$EMA_ALPHA" "$EMA_START" "$EMA_END" "$EMA_STRIDE" "$DTYPE_LABEL" "$MERGE_SHA" "${SLURM_JOB_ID:-}" "${SEL[@]}" <<'PYEOF'
import json, os, sys
out_path, ckpt, alpha, start, end, stride, dtype, commit, job = sys.argv[1:10]
iters = [int(x) for x in sys.argv[10:]]
payload = {
    "checkpoints": ckpt,
    "iterations": iters,
    "alpha": float(alpha),
    "start": int(start),
    "end": int(end) if end else None,
    "stride": int(stride),
    "dtype": dtype,
    "bias_correction": True,
    "merge_commit": commit,
    "job": job,
}
tmp = out_path + ".tmp"
with open(tmp, "w") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
os.replace(tmp, out_path)
PYEOF
echo "END $(date): $EMA_OUT (tracker $(cat "$EMA_OUT/latest_checkpointed_iteration.txt"))"
