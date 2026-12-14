#!/bin/bash
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --no-requeue
# The EMA job of ema.sh (settings and recipe there): the saved iterations of CKPT from EMA_START on, every EMA_STRIDE-th
# counted back from the last (the last is always in), merged in order by merge.py with four workers (one per GPU).
set -euo pipefail
for v in CKPT EMA_ALPHA EMA_OUT MERGE_DIR SFT_EDF; do [ -n "${!v:-}" ] || { echo "ERROR: $v is not set (submit with ema.sh)"; exit 1; }; done
mapfile -t ITERS < <(find "$CKPT" -maxdepth 1 -type d -name 'iter_[0-9]*' -printf '%f\n' | sed -E 's/^iter_0*([0-9]+)$/\1/' | sort -n)
SEL=()
for (( i=${#ITERS[@]}-1, k=0; i>=0; i--, k++ )); do
    [ "${ITERS[$i]}" -ge "${EMA_START:-0}" ] || break
    (( k % ${EMA_STRIDE:-1} == 0 )) && SEL=("${ITERS[$i]}" "${SEL[@]}")
done
[ ${#SEL[@]} -ge 2 ] || { echo "ERROR: ${#SEL[@]} checkpoint(s) of ${#ITERS[@]} under $CKPT from iteration ${EMA_START:-0}: nothing to average"; exit 1; }
if [ -e "$EMA_OUT/latest_checkpointed_iteration.txt" ]; then
    echo "ERROR: $EMA_OUT already holds a merge; set EMA_OUT to a new folder"; exit 1
fi
# bf16 like the training weights, as the HF export and RL expect; EMA_FP32=1 keeps fp32 (to merge the merge again).
SAVE_DTYPE=--no-save-fp32; if [ "${EMA_FP32:-0}" = 1 ]; then SAVE_DTYPE=""; fi
echo "START $(date): EMA alpha $EMA_ALPHA (bias-corrected, ${SAVE_DTYPE:-fp32}) of ${#SEL[@]} checkpoints: ${SEL[*]}"
echo "  $CKPT -> $EMA_OUT; merge.py $(git -C "$MERGE_DIR" rev-parse --short HEAD)"
export MASTER_ADDR=$(hostname) MASTER_PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))   # scontrol is not in the container
srun -lu --network=disable_rdzv_get --environment="$SFT_EDF" bash -c "
    export PYTHONPATH=${MERGE_DIR@Q} TMPDIR=/tmp/\$USER-\$SLURM_JOB_ID; mkdir -p \$TMPDIR; cd ${MERGE_DIR@Q}
    python3 tools/checkpoint/merge.py --checkpoints ${CKPT@Q} --iterations ${SEL[*]} --method ema \
        --ema-alpha $EMA_ALPHA --ema-bias-correction $SAVE_DTYPE --output ${EMA_OUT@Q}"
# merge.py writes a release checkpoint; it becomes iter_<last merged iteration> with its tracker, like a training
# checkpoint (merge.py keeps the last source's iteration in common.pt), which the HF exporter's provenance check needs.
if [ -d "$EMA_OUT/release" ]; then
    last=${SEL[$(( ${#SEL[@]} - 1 ))]}
    mv "$EMA_OUT/release" "$EMA_OUT/iter_$(printf %07d "$last")"
    echo "$last" > "$EMA_OUT/latest_checkpointed_iteration.txt"
fi
cat > "$EMA_OUT/ema_sources.json" <<EOF
{"checkpoints": "$CKPT", "iterations": [$(IFS=,; echo "${SEL[*]}")], "alpha": $EMA_ALPHA, "bias_correction": true,
 "merge_commit": "$(git -C "$MERGE_DIR" rev-parse HEAD)", "job": "$SLURM_JOB_ID"}
EOF
echo "END $(date): $EMA_OUT (tracker $(cat "$EMA_OUT/latest_checkpointed_iteration.txt" 2>/dev/null))"
