#!/bin/bash
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=36
#SBATCH --mem=800G
#SBATCH --dependency=singleton   # serialize jobs with this name
#SBATCH --no-requeue             # successors are separate jobs

# Slurm training job for the megatron-sft backend, submitted by launch.sh.
# Assembles Megatron-LM-MoE (--ap-sft) arguments from recipe model_args and job
# env vars, prepares container deps (FLA, strtok shim, node-local JIT caches),
# records run lineage, optionally launches hang diagnostics, handles
# checkpoint resume plus AUTO_REQUEUE job chaining, and supports LR schedules
# (including WSD) and EVAL_ONLY validation runs.
# shellcheck source-path=SCRIPTDIR

set -euo pipefail

# --- Set host process limits ---
# Slurm may not propagate this limit to container tasks, so reset it there too.
ulimit -c 0

# --- Parse resume mode and locate backend helpers ---
REQUIRE_RESUME=0
RESUME_ARGS=()
while [ $# -gt 0 ]; do
    case $1 in
        --resume) REQUIRE_RESUME=1; RESUME_ARGS=(--resume); shift ;;
        *) echo "Unknown argument: $1"; echo "Usage: $0 [--resume]"; exit 1 ;;
    esac
done

# Resolve the submitted script path; Slurm runs a spool copy.
SELF=""
if [ -n "${SLURM_JOB_ID:-}" ]; then
    SELF=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -1 || true)
    [ -f "$SELF" ] || echo "WARNING: could not read this job's script path from scontrol; falling back to ${BASH_SOURCE[0]}"
fi
[ -f "$SELF" ] || SELF=$(readlink -f "${BASH_SOURCE[0]}")
BACKEND_DIR=${BACKEND_DIR:-$(cd "$(dirname "$SELF")/.." && pwd)}
# shellcheck source=../lib/validation.lib.sh
source "$BACKEND_DIR/lib/validation.lib.sh"
# shellcheck source=../lib/runtime.lib.sh
source "$BACKEND_DIR/lib/runtime.lib.sh"

# --- Validate inputs and prepare run paths ---
need() { local v; for v in "$@"; do [ -n "${!v:-}" ] || { echo "ERROR: $v is not set (launch through run.sh / backends/megatron-sft/launch.sh)"; exit 1; }; done; }
need MEGATRON_LM_DIR CONTAINER_ENV TOKENIZER_MODEL WORK_DIR CACHE_DIR EXP_NAME CKPT_DIR BASE_CKPT_DIR SFT_DATA_ROOT \
     MODEL_ARGS_FILE SEQ_LEN MBS GBS TP PP EP CP EPOCHS LR MLR GAINS_LR MIN_LR FLA_VERSION FLA_GATE_URL
DATASET_CACHE_DIR=${DATASET_CACHE_DIR:-$CACHE_DIR/dataset}
BASE_CKPT_ITER=${BASE_CKPT_ITER:-}
SFT_DATA_GLOB=${SFT_DATA_GLOB:-tokens}
SFT_DATA_DEPTH=${SFT_DATA_DEPTH:-1}
[[ "$SFT_DATA_DEPTH" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: SFT_DATA_DEPTH must be a positive integer (got '$SFT_DATA_DEPTH')"; exit 1; }
LOSS_MASK=${LOSS_MASK:-auto}
CP_IMPL=${CP_IMPL:-kcp}
PP_LAYOUT=${PP_LAYOUT:-}
KDA_LEVERS=${KDA_LEVERS:-}

[ -f "$MEGATRON_LM_DIR/megatron/training/datasets/apertus_sft_dataset.py" ] \
    || { echo "ERROR: $MEGATRON_LM_DIR has no Apertus SFT trainer; run backends/megatron-sft/setup/setup.sh"; exit 1; }
[ -e "$CONTAINER_ENV" ]                  || { echo "ERROR: container definition not found: $CONTAINER_ENV"; exit 1; }
[ -f "$TOKENIZER_MODEL/tokenizer.json" ] || { echo "ERROR: no tokenizer.json under TOKENIZER_MODEL=$TOKENIZER_MODEL"; exit 1; }
for ctl in output_start_token output_end_token wait_token; do
    grep -q "$ctl" "$TOKENIZER_MODEL/tokenizer_config.json" 2>/dev/null \
        || { echo "ERROR: $TOKENIZER_MODEL registers no extra_special_tokens.$ctl; --ap-sft needs output_start_token, output_end_token and wait_token"; exit 1; }
done
[ -d "$SFT_DATA_ROOT" ]                  || { echo "ERROR: SFT_DATA_ROOT not found: $SFT_DATA_ROOT"; exit 1; }
[ -f "$MODEL_ARGS_FILE" ]                || { echo "ERROR: MODEL_ARGS_FILE not found: $MODEL_ARGS_FILE"; exit 1; }

if [ "$REQUIRE_RESUME" = 1 ] && [ ! -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
    echo "ERROR: --resume requires an SFT checkpoint in CKPT_DIR=$CKPT_DIR; check the run name or set CKPT_DIR"
    exit 1
fi
TENSORBOARD_DIR=$WORK_DIR/runs/tb-${SLURM_JOB_ID:-interactive}
WANDB_SAVE_DIR=$WORK_DIR/runs
PACKAGE_DIR=$CACHE_DIR/packages
FLA_DIR=$CACHE_DIR/packages-fla-$FLA_VERSION-$(printf '%s' "$FLA_GATE_URL" | md5sum | cut -c1-8)
JITCACHE_ROOT=$CACHE_DIR/jitcache

# --- Load recipe model flags and runtime defaults ---
MODEL_ARGS=()
while read -r -a parts; do
    [ ${#parts[@]} -gt 0 ] && MODEL_ARGS+=("${parts[@]}")
done < "$MODEL_ARGS_FILE"

SEED=${SEED:-42}
PACK=${PACK:-1}
PACKING_STRATEGY=${PACKING_STRATEGY:-bfd}
MAX_DOCS_PER_BIN=${MAX_DOCS_PER_BIN:-64}
SAVE_INTERVAL=${SAVE_INTERVAL:-250}
NO_SAVE=${NO_SAVE:-0}
case "$NO_SAVE" in 0|1) ;; *) echo "ERROR: NO_SAVE must be 0 or 1 (got '$NO_SAVE')"; exit 1 ;; esac
EXIT_DURATION_MINS=${EXIT_DURATION_MINS:-705}
DIST_TIMEOUT_MIN=${DIST_TIMEOUT_MIN:-60}         # Covers the first dataset index build.
configure_validation 0
EVAL_ONLY=${EVAL_ONLY:-0}
case "$EVAL_ONLY" in 0|1) ;; *) echo "ERROR: EVAL_ONLY must be 0 or 1 (got '$EVAL_ONLY')"; exit 1 ;; esac
if [ "$EVAL_ONLY" = 1 ]; then
    [ "$VALIDATION_MODE" != off ] || { echo "ERROR: EVAL_ONLY=1 needs validation sets (VALID_ROOT / VALID_DATA_PREFIXES or VALID_PCT)"; exit 1; }
    NO_SAVE=1
fi
[ "$NO_SAVE" = 0 ] || [ "${AUTO_REQUEUE:-0}" = 0 ] || { echo "ERROR: NO_SAVE=1 (or EVAL_ONLY=1) leaves nothing to resume; do not combine it with AUTO_REQUEUE=1"; exit 1; }
EXIT_ITERS=${EXIT_ITERS:-}
[[ -z "$EXIT_ITERS" || "$EXIT_ITERS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: EXIT_ITERS must be a positive integer (got '$EXIT_ITERS')"; exit 1; }

AUTO_REQUEUE=${AUTO_REQUEUE:-0}
TOTAL_ITERS=${TOTAL_ITERS:-}
MAX_REQUEUES=${MAX_REQUEUES:-20}
REQUEUE_COUNT=${REQUEUE_COUNT:-0}
CKPT_STAGING=${CKPT_STAGING:-streamed}
HANG_CATCHER=${HANG_CATCHER:-0}
JITCACHE_LOCAL=${JITCACHE_LOCAL:-1}
DG_CACHE_LOCAL=${DG_CACHE_LOCAL:-1}
TRITON_TAR=${TRITON_TAR:-}
DG_CACHE_STORE=${DG_CACHE_STORE:-}

ROUTER_LR=${ROUTER_LR:-}
QB_EMA=${QB_EMA:-0.9}
LR_DECAY_ITERS=${LR_DECAY_ITERS:-}
[[ -z "$LR_DECAY_ITERS" || "$LR_DECAY_ITERS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: LR_DECAY_ITERS must be a positive integer (got '$LR_DECAY_ITERS')"; exit 1; }
LR_WARMUP_FRACTION=${LR_WARMUP_FRACTION:-0.03}
LR_SCHEDULE=${LR_SCHEDULE:-cosine}
case "$LR_SCHEDULE" in cosine|constant|linear|inverse-square-root|WSD) ;;
    *) echo "ERROR: LR_SCHEDULE must be cosine, constant, linear, inverse-square-root or WSD (got '$LR_SCHEDULE')"; exit 1 ;; esac
LR_WSD_DECAY_STYLE=${LR_WSD_DECAY_STYLE:-}
LR_WSD_DECAY_ITERS=${LR_WSD_DECAY_ITERS:-}
LR_WSD_DECAY_FRACTION=${LR_WSD_DECAY_FRACTION:-}
OVERRIDE_OPT_PARAM_SCHEDULER=${OVERRIDE_OPT_PARAM_SCHEDULER:-0}
case "$OVERRIDE_OPT_PARAM_SCHEDULER" in
    ""|0|false) OVERRIDE_OPT_PARAM_SCHEDULER=0 ;;
    1|true)     OVERRIDE_OPT_PARAM_SCHEDULER=1 ;;
    *) echo "ERROR: OVERRIDE_OPT_PARAM_SCHEDULER must be 0, 1, true or false (got '$OVERRIDE_OPT_PARAM_SCHEDULER')"; exit 1 ;;
esac
if [ "$LR_SCHEDULE" = WSD ]; then
    LR_WSD_DECAY_STYLE=${LR_WSD_DECAY_STYLE:-cosine}
    case "$LR_WSD_DECAY_STYLE" in cosine|linear|exponential|minus_sqrt) ;;
        *) echo "ERROR: LR_WSD_DECAY_STYLE must be cosine, linear, exponential or minus_sqrt (got '$LR_WSD_DECAY_STYLE')"; exit 1 ;; esac
    if [ -n "$LR_WSD_DECAY_ITERS" ] && [ -n "$LR_WSD_DECAY_FRACTION" ]; then
        echo "ERROR: set either LR_WSD_DECAY_ITERS or LR_WSD_DECAY_FRACTION, not both"
        exit 1
    fi
    [[ -z "$LR_WSD_DECAY_ITERS" || "$LR_WSD_DECAY_ITERS" =~ ^[1-9][0-9]*$ ]] \
        || { echo "ERROR: LR_WSD_DECAY_ITERS must be a positive integer (got '$LR_WSD_DECAY_ITERS')"; exit 1; }
    if [ -n "$LR_WSD_DECAY_FRACTION" ]; then
        if ! [[ "$LR_WSD_DECAY_FRACTION" =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$ ]] \
            || ! awk -v f="$LR_WSD_DECAY_FRACTION" 'BEGIN { exit !(f > 0 && f <= 1) }'; then
            echo "ERROR: LR_WSD_DECAY_FRACTION must be in (0, 1] (got '$LR_WSD_DECAY_FRACTION')"
            exit 1
        fi
        awk -v w="$LR_WARMUP_FRACTION" -v f="$LR_WSD_DECAY_FRACTION" 'BEGIN { exit !(w + f <= 1.0 + 1e-9) }' \
            || { echo "ERROR: LR_WARMUP_FRACTION ($LR_WARMUP_FRACTION) + LR_WSD_DECAY_FRACTION ($LR_WSD_DECAY_FRACTION) > 1.0"; exit 1; }
    fi
    if [ "$EVAL_ONLY" = 0 ] && [ -z "$LR_WSD_DECAY_ITERS" ] && [ -z "$LR_WSD_DECAY_FRACTION" ]; then
        echo "ERROR: LR_SCHEDULE=WSD requires LR_WSD_DECAY_ITERS (lr.wsd_decay_iters) or LR_WSD_DECAY_FRACTION (lr.wsd_decay_fraction)"
        exit 1
    fi
fi

HYPERSPHERE_PRESERVE_INIT=${HYPERSPHERE_PRESERVE_INIT:-1}
MUON_LOG=${MUON_LOG:-0}                          # Extra logging may exceed TorchDynamo's recompile limit.
MUON_LOG_INTERVAL=${MUON_LOG_INTERVAL:-5}

# --- Validate run budget and parallel layout ---
echo "START TIME: $(date)"
if [ "$AUTO_REQUEUE" = 1 ] && [[ ! "$TOTAL_ITERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: AUTO_REQUEUE=1 needs TOTAL_ITERS=<N> from config/preflight.py or the 'Apertus SFT: ... ; <N> iterations' log line"
    exit 1
fi
GPUS=${SLURM_NTASKS:-$(( ${SLURM_NNODES:-${NODES:-1}} * 4 ))}
DP=$(( GPUS / (TP * PP * CP) ))
case "$MUON_LOG" in 0|1) ;; *) echo "ERROR: MUON_LOG must be 0 or 1 (got '$MUON_LOG')"; exit 1 ;; esac
case "$HYPERSPHERE_PRESERVE_INIT" in 0|1) ;; *) echo "ERROR: HYPERSPHERE_PRESERVE_INIT must be 0 or 1"; exit 1 ;; esac
case "$CP_IMPL" in kcp|a2a) ;; *) echo "ERROR: CP_IMPL must be kcp or a2a (got '$CP_IMPL')"; exit 1 ;; esac
case "$CKPT_STAGING" in pinned|streamed) ;; *) echo "ERROR: CKPT_STAGING must be pinned or streamed (got '$CKPT_STAGING')"; exit 1 ;; esac
case "$HANG_CATCHER" in 0|1) ;; *) echo "ERROR: HANG_CATCHER must be 0 or 1 (got '$HANG_CATCHER')"; exit 1 ;; esac
case "$JITCACHE_LOCAL" in 0|1) ;; *) echo "ERROR: JITCACHE_LOCAL must be 0 or 1 (got '$JITCACHE_LOCAL')"; exit 1 ;; esac
case "$DG_CACHE_LOCAL" in 0|1) ;; *) echo "ERROR: DG_CACHE_LOCAL must be 0 or 1 (got '$DG_CACHE_LOCAL')"; exit 1 ;; esac
[ "$DP" -gt 0 ] && [ $(( GPUS % (TP * PP * CP) )) -eq 0 ] || { echo "ERROR: $GPUS GPUs not divisible by TP($TP) x PP($PP) x CP($CP)"; exit 1; }
[ "$CP" -eq 1 ] || [ $(( SEQ_LEN % (2 * CP) )) -eq 0 ] || { echo "ERROR: SEQ_LEN ($SEQ_LEN) must be a multiple of 2*CP ($(( 2 * CP )))"; exit 1; }
# Expert groups use TP x CP x DP ranks per PP stage (expert TP=1).
[ $(( TP * CP * DP % EP )) -eq 0 ]    || { echo "ERROR: EP=$EP does not divide TP x CP x DP = $(( TP * CP * DP )); change EP or the node count"; exit 1; }
[ $(( GBS % (MBS * DP) )) -eq 0 ]     || { echo "ERROR: --ap-sft-epochs needs GBS ($GBS) divisible by MBS ($MBS) x DP ($DP) = $(( MBS * DP ))"; exit 1; }
if [ -n "$PP_LAYOUT" ] && [ "$PP" -gt 1 ]; then
    # Interleaved pipeline schedules (PP_LAYOUT) need at least PP micro-batches per rank.
    [ $(( GBS / (MBS * DP) )) -ge "$PP" ] \
        || { echo "ERROR: $(( GBS / (MBS * DP) )) micro-batches/rank < PP=$PP; use fewer nodes or a larger GBS"; exit 1; }
fi

# --- Set process environment and distributed rendezvous ---
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_CPP_LOG_LEVEL=WARNING
export OMP_NUM_THREADS=18
export NUMEXPR_NUM_THREADS=18
export NUMEXPR_MAX_THREADS=512
export TOKENIZERS_PARALLELISM=false
export TMPDIR=/tmp/$USER-${SLURM_JOB_ID:-$$}
export NCCL_GRAPH_REGISTER=${NCCL_GRAPH_REGISTER:-0}
export UCCL_EP_TRANSPORT=${UCCL_EP_TRANSPORT:-cxi}
export UCCL_EP_DISPATCH_CONFIG=${UCCL_EP_DISPATCH_CONFIG:-24,40,512,32,512}
export UCCL_EP_COMBINE_CONFIG=${UCCL_EP_COMBINE_CONFIG:-24,7,512,32,512}
export UCCL_EP_CPU_TIMEOUT_SECS=${UCCL_EP_CPU_TIMEOUT_SECS:-6000}
configure_strtok_shim
# Remove host venv paths before entering the container.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    echo "env  dropping leaked VIRTUAL_ENV=$VIRTUAL_ENV from the job environment"
    PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd: -)
    export PATH
    unset VIRTUAL_ENV
fi
if [ -z "${DRY_RUN:-}" ]; then
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1 || true)
    [ -n "$MASTER_ADDR" ] || { echo "ERROR: could not resolve the first node of $SLURM_JOB_NODELIST"; exit 1; }
else
    MASTER_ADDR=$(hostname)
fi
export MASTER_ADDR
export MASTER_PORT=${MASTER_PORT:-25678}

# --- Define transformer, sequence, and SFT arguments ---
TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    --main-grads-dtype fp32
)

SEQUENCE_ARGS=(
    --seq-length "$SEQ_LEN"
    --max-position-embeddings "$SEQ_LEN"
)

SFT_ARGS=(
    --ap-sft
    --calculate-per-token-loss          # required by --ap-sft
    --ap-sft-report-assistant-loss
)
# --ap-sft-epochs refuses --skip-train, so EVAL_ONLY runs one skipped iteration.
if [ "$EVAL_ONLY" = 1 ]; then
    SFT_ARGS+=(--train-iters 1)
else
    SFT_ARGS+=(--ap-sft-epochs "$EPOCHS")
fi
if [ "$PACK" = 1 ]; then
    SFT_ARGS+=(
        --ap-sft-pack-samples
        --ap-sft-packing-strategy "$PACKING_STRATEGY"
        --max-docs-per-bin-sft "$MAX_DOCS_PER_BIN"
    )
fi

# --- Define training and regularization arguments ---
TRAINING_ARGS=(
    --micro-batch-size "$MBS"
    --global-batch-size "$GBS"
    --exit-duration-in-mins "$EXIT_DURATION_MINS"
    --log-interval 1
    --eval-iters "$EVAL_ITERS"
    --eval-interval "$EVAL_INTERVAL"
    --optimizer md_decoupling
    --dataloader-type single            # required by --ap-sft-epochs
    --manual-gc
    --manual-gc-interval 100
    --log-memory-interval 20
    --log-device-memory-used
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --no-create-attention-mask-in-dataloader
    --distributed-timeout-minutes "$DIST_TIMEOUT_MIN"
    --no-check-for-nan-in-loss-and-grad
    --check-grad-norm
    --check-grad-norm-threshold 5.0
    --recompute-granularity selective
    --recompute-modules qkv_fine
)
[ "$EVAL_ONLY" = 0 ] || TRAINING_ARGS+=(--skip-train)

REGULARIZATION_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --weight-decay 0.0
    --adam-beta1 0.9
    --adam-beta2 0.95
)

# --- Define optimizer and learning-rate arguments ---
# MD/Muon requires the layer-wise optimizer; keep --overlap-param-gather off.
OPTIMIZER_ARGS=(
    --matrix-lr "$MLR"
    --gains-lr "$GAINS_LR"
    --min-lr-mode absolute
    --use-orthogonal-updates
    --muon-coefficient-type polar_express
    --muon-scale-mode shape_up
    --muon-router-scale-mode none
    --muon-momentum 0.95
    --muon-use-nesterov
    --hypersphere-mode row
    --hypersphere-embedding-mode row
    --hypersphere-router-mode row
    --hypersphere-radius-mode fan_in
    --md-router-use-orthogonal-updates True
    --hypersphere-gains-mode rowcol
    --hypersphere-gains-mode-router rowcol
    --hypersphere-gains-mode-embedding none
    --gain-parametrization softplus
    --use-layer-wise-distributed-optimizer
    --overlap-grad-reduce
)
if [ "$HYPERSPHERE_PRESERVE_INIT" = 1 ]; then
    OPTIMIZER_ARGS+=(--hypersphere-preserve-init)
fi
if [ "$MUON_LOG" = 1 ]; then
    OPTIMIZER_ARGS+=(
        --log-muon-gains
        --log-muon-sparsity
        --log-muon-per-layer
        --muon-sparsity-thresholds 1e-8 1e-12
        --muon-log-interval "$MUON_LOG_INTERVAL"
    )
fi

if [ -n "$ROUTER_LR" ]; then OPTIMIZER_ARGS+=(--router-lr "$ROUTER_LR"); fi
if [ -n "$QB_EMA" ]; then MODEL_ARGS+=(--moe-router-quantile-balancing-ema "$QB_EMA"); fi

LEARNING_RATE_ARGS=(
    --lr "$LR"
    --min-lr "$MIN_LR"
    --lr-decay-style "$LR_SCHEDULE"
    --lr-warmup-fraction "$LR_WARMUP_FRACTION"
)
if [ -n "$LR_DECAY_ITERS" ]; then LEARNING_RATE_ARGS+=(--lr-decay-iters "$LR_DECAY_ITERS"); fi
if [ "$OVERRIDE_OPT_PARAM_SCHEDULER" = 1 ]; then LEARNING_RATE_ARGS+=(--override-opt_param-scheduler); fi

INITIALIZATION_ARGS=(
    --seed "$SEED"
)

# --- Define precision, parallel, logging, and tokenizer arguments ---
MIXED_PRECISION_ARGS=(
    --bf16
)

DISTRIBUTED_ARGS=(
    --tensor-model-parallel-size "$TP"
    --pipeline-model-parallel-size "$PP"
    --context-parallel-size "$CP"
    --expert-model-parallel-size "$EP"
)
if [ "$CP" -gt 1 ]; then
    DISTRIBUTED_ARGS+=(--linear-attention-cp-impl "$CP_IMPL")
fi
if [ "$TP" -gt 1 ]; then
    DISTRIBUTED_ARGS+=(--sequence-parallel)
fi
if [ -n "$PP_LAYOUT" ] && [ "$PP" -gt 1 ]; then
    DISTRIBUTED_ARGS+=(--pipeline-model-parallel-layout "$PP_LAYOUT")
fi

LOGGING_ARGS=(
    --log-throughput
    --log-progress
    --log-params-norm
    --log-memory-to-tensorboard
    --tensorboard-dir "$TENSORBOARD_DIR"
    --tensorboard-log-interval 1
    --log-timers-to-tensorboard
)

TOKENIZER_ARGS=(
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model "$TOKENIZER_MODEL"
)

# --- Discover datasets and validate the optional manifest ---
mapfile -t DATA_PATH_LIST < <(find -L "${SFT_DATA_ROOT%/}" -maxdepth "$SFT_DATA_DEPTH" -type f -name "${SFT_DATA_GLOB}.bin" ! -name '*.loss_weights.bin' | sed -E 's/\.bin$//' | LC_ALL=C sort -u)
[ ${#DATA_PATH_LIST[@]} -gt 0 ] || { echo "ERROR: no ${SFT_DATA_GLOB}.bin under $SFT_DATA_ROOT"; exit 1; }
for p in "${DATA_PATH_LIST[@]}"; do
    [ -f "$p.idx" ] || { echo "ERROR: $p.bin has no matching $p.idx"; exit 1; }
done
if [ -n "${DATA_MANIFEST:-}" ]; then
    [ -f "$DATA_MANIFEST" ] || { echo "ERROR: DATA_MANIFEST not found: $DATA_MANIFEST"; exit 1; }
    MANIFEST_FOUND=()
    for _p in "${DATA_PATH_LIST[@]}"; do
        _rel=${_p#"${SFT_DATA_ROOT%/}/"}
        if [ "$SFT_DATA_DEPTH" -gt 1 ] && [[ "$_rel" == */* ]]; then
            _rel=${_rel%/*}
        fi
        MANIFEST_FOUND+=("$_rel")
    done
    unset _p _rel
    if ! diff -u <(printf '%s\n' "${MANIFEST_FOUND[@]}" | LC_ALL=C sort) <(grep -v '^[[:space:]]*\(#\|$\)' "$DATA_MANIFEST" | LC_ALL=C sort) >/dev/null; then
        echo "ERROR: data prefixes under $SFT_DATA_ROOT differ from DATA_MANIFEST=$DATA_MANIFEST"
        diff -u <(printf '%s\n' "${MANIFEST_FOUND[@]}" | LC_ALL=C sort) <(grep -v '^[[:space:]]*\(#\|$\)' "$DATA_MANIFEST" | LC_ALL=C sort) || true
        exit 1
    fi
fi
case "$LOSS_MASK" in
    auto|on|off) SFT_ARGS+=(--ap-sft-loss-mask "$LOSS_MASK") ;;
    *) echo "ERROR: LOSS_MASK must be auto, on or off (got '$LOSS_MASK')"; exit 1 ;;
esac

# --- Build data, checkpoint, and experiment-tracking arguments ---
build_data_args
DATA_ARGS+=(
    --data-cache-path "$DATASET_CACHE_DIR"
    --num-workers "${NUM_WORKERS:-1}"
)
if [ "$LR_SCHEDULE" = WSD ] && [ "$EVAL_ONLY" = 0 ]; then
    WSD_TOTAL_ITERS="${LR_DECAY_ITERS:-$TOTAL_ITERS}"
    if [ -z "$LR_WSD_DECAY_ITERS" ]; then
        if [ -z "$WSD_TOTAL_ITERS" ]; then
            if [ "${VALID_PCT:-0}" != 0 ]; then
                echo "WARNING: VALID_PCT=$VALID_PCT holds out validation data, but preflight.py packs 100% of each prefix; set TOTAL_ITERS or LR_WSD_DECAY_ITERS for exact WSD length"
            fi
            PREFLIGHT_ARGS=(
                --seq-len "$SEQ_LEN" --gbs "$GBS" --epochs "$EPOCHS" --cp "$CP" --sp "$(( TP > 1 ? TP : 0 ))" --seed "$SEED"
                --packing-strategy "$PACKING_STRATEGY" --max-docs-per-bin "$MAX_DOCS_PER_BIN" --quiet
            )
            [ "$PACK" = 1 ] || PREFLIGHT_ARGS+=(--no-pack-samples)
            for _dp in "${DATA_PATH_LIST[@]}"; do PREFLIGHT_ARGS+=(--data "$_dp"); done
            unset _dp
            if python3 -c "import numpy" >/dev/null 2>&1; then
                PREFLIGHT_OUT=$(python3 "$BACKEND_DIR/config/preflight.py" "${PREFLIGHT_ARGS[@]}" 2>&1) || {
                    echo "ERROR: config/preflight.py failed while deriving lr.wsd_decay_fraction=$LR_WSD_DECAY_FRACTION:"
                    echo "$PREFLIGHT_OUT"
                    exit 1
                }
            elif [ -z "${DRY_RUN:-}" ]; then
                PREFLIGHT_OUT=$(srun --nodes=1 --ntasks=1 --overlap --network=disable_rdzv_get --environment="$CONTAINER_ENV" \
                    python3 "$BACKEND_DIR/config/preflight.py" "${PREFLIGHT_ARGS[@]}" 2>&1) || {
                    echo "ERROR: in-container config/preflight.py failed while deriving lr.wsd_decay_fraction=$LR_WSD_DECAY_FRACTION:"
                    echo "$PREFLIGHT_OUT"
                    exit 1
                }
            else
                echo "ERROR: host python3 lacks numpy; pass TOTAL_ITERS=<N> or LR_WSD_DECAY_ITERS=<N> for DRY_RUN with lr.wsd_decay_fraction"
                exit 1
            fi
            WSD_TOTAL_ITERS=$(printf '%s\n' "$PREFLIGHT_OUT" | tail -n 1 | tr -d '[:space:]')
            [[ "$WSD_TOTAL_ITERS" =~ ^[1-9][0-9]*$ ]] || {
                echo "ERROR: unexpected output from config/preflight.py for lr.wsd_decay_fraction=$LR_WSD_DECAY_FRACTION: '$PREFLIGHT_OUT'"
                exit 1
            }
        fi
        LR_WSD_DECAY_ITERS=$(awk -v t="$WSD_TOTAL_ITERS" -v f="$LR_WSD_DECAY_FRACTION" 'BEGIN { n = int(t * f + 0.5); print (n < 1 ? 1 : n) }')
        echo "wsd  derived --lr-wsd-decay-iters=$LR_WSD_DECAY_ITERS from fraction $LR_WSD_DECAY_FRACTION of $WSD_TOTAL_ITERS iters"
        # Clear fraction so AUTO_REQUEUE=1 passes only the derived iters to successor jobs.
        LR_WSD_DECAY_FRACTION=""
        export LR_WSD_DECAY_ITERS LR_WSD_DECAY_FRACTION
    fi
    if [ -n "$WSD_TOTAL_ITERS" ]; then
        [ "$LR_WSD_DECAY_ITERS" -le "$WSD_TOTAL_ITERS" ] || {
            echo "ERROR: LR_WSD_DECAY_ITERS ($LR_WSD_DECAY_ITERS) exceeds decay horizon ($WSD_TOTAL_ITERS iters)"
            exit 1
        }
        WSD_WARMUP_ITERS=$(awk -v t="$WSD_TOTAL_ITERS" -v w="$LR_WARMUP_FRACTION" 'BEGIN { print int(t * w + 0.5) }')
        [ $(( WSD_WARMUP_ITERS + LR_WSD_DECAY_ITERS )) -le "$WSD_TOTAL_ITERS" ] || {
            echo "ERROR: warmup ($WSD_WARMUP_ITERS iters) + LR_WSD_DECAY_ITERS ($LR_WSD_DECAY_ITERS) exceeds decay horizon ($WSD_TOTAL_ITERS iters)"
            exit 1
        }
    fi
    LEARNING_RATE_ARGS+=(
        --lr-wsd-decay-style "$LR_WSD_DECAY_STYLE"
        --lr-wsd-decay-iters "$LR_WSD_DECAY_ITERS"
    )
fi

RUN_ARGS=(--load "$CKPT_DIR")
[ "$BASE_CKPT_DIR" = none ] || RUN_ARGS+=(--exit-on-missing-checkpoint)
[ "$NO_SAVE" = 1 ] || RUN_ARGS+=(--save "$CKPT_DIR" --save-interval "$SAVE_INTERVAL")
RUN_ARGS+=(
    --ckpt-format torch_dist
    --ckpt-fully-parallel-load
    --ckpt-staging "$CKPT_STAGING"
)
[ -z "${TIMING_LOG_LEVEL:-}" ] || RUN_ARGS+=(--timing-log-level "$TIMING_LOG_LEVEL" --timing-log-option minmax)
if [ -n "$EXIT_ITERS" ]; then
    [ "$AUTO_REQUEUE" = 0 ] || { echo "ERROR: EXIT_ITERS ends the run early; do not combine it with AUTO_REQUEUE=1"; exit 1; }
    RUN_ARGS+=(--exit-interval "$EXIT_ITERS")
fi
if [ -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
    RESUME_FROM="$CKPT_DIR ($(tr -dc '0-9' < "$CKPT_DIR/latest_checkpointed_iteration.txt"))"
elif [ "$BASE_CKPT_DIR" = none ]; then
    RESUME_FROM="random init (BASE_CKPT_DIR=none)"
else
    [ -f "$BASE_CKPT_DIR/latest_checkpointed_iteration.txt" ] \
        || { [ -n "$BASE_CKPT_ITER" ] && [ -d "$BASE_CKPT_DIR/iter_$(printf %07d "$BASE_CKPT_ITER")" ]; } \
        || { echo "ERROR: no Megatron checkpoint under BASE_CKPT_DIR=$BASE_CKPT_DIR (no tracker file, no iter_<base_iteration>)"; exit 1; }
    RESUME_FROM="base: $BASE_CKPT_DIR (${BASE_CKPT_ITER:-$(tr -dc '0-9' < "$BASE_CKPT_DIR/latest_checkpointed_iteration.txt")})"
    if [ ! -f "$BASE_CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
        # Megatron checks latest_checkpointed_iteration.txt even when --ckpt-step is set.
        BASE_ITER_DIR="iter_$(printf %07d "$BASE_CKPT_ITER")"
        BASE_LINK_DIR="$WORK_DIR/base-links/$(basename "$BASE_CKPT_DIR")-$(printf %s "$BASE_CKPT_DIR" | md5sum | cut -c1-8)-$BASE_ITER_DIR"
        mkdir -p "$BASE_LINK_DIR"
        ln -sfn "$BASE_CKPT_DIR/$BASE_ITER_DIR" "$BASE_LINK_DIR/$BASE_ITER_DIR"
        echo "$BASE_CKPT_ITER" > "$BASE_LINK_DIR/latest_checkpointed_iteration.txt"
        BASE_CKPT_DIR="$BASE_LINK_DIR"
    fi
    RUN_ARGS+=(--pretrained-checkpoint "$BASE_CKPT_DIR" --finetune)
    if [ -n "$BASE_CKPT_ITER" ]; then RUN_ARGS+=(--ckpt-step "$BASE_CKPT_ITER"); fi
fi
# Read the W&B key inside the job so it is never logged or serialized at submit time.
if [ -n "${WANDB_PROJECT:-}" ] && [ -z "${WANDB_API_KEY:-}" ] && [ -r "${WANDB_KEY_FILE:-}" ]; then
    WANDB_API_KEY=$(< "$WANDB_KEY_FILE"); export WANDB_API_KEY
fi
if [ -n "${WANDB_PROJECT:-}" ] && [ -n "${WANDB_API_KEY:-}" ]; then
    WANDB_ENTITY=${WANDB_ENTITY:-apertus}
    export WANDB_PROJECT WANDB_ENTITY WANDB_NAME=$EXP_NAME-${SLURM_JOB_ID:-interactive}
    RUN_ARGS+=(
        --wandb-project "$WANDB_PROJECT"
        --wandb-exp-name "$EXP_NAME-${SLURM_JOB_ID:-interactive}"
        --wandb-save-dir "$WANDB_SAVE_DIR"
        --wandb-entity "$WANDB_ENTITY"
    )
else
    export WANDB_MODE=disabled
fi

# --- Assemble the final Megatron command line ---
MEGATRON_ARGS=(
    "${TRANSFORMER_ENGINE_ARGS[@]}"
    "${SEQUENCE_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${TRAINING_ARGS[@]}"
    "${REGULARIZATION_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${LEARNING_RATE_ARGS[@]}"
    "${INITIALIZATION_ARGS[@]}"
    "${MIXED_PRECISION_ARGS[@]}"
    "${DISTRIBUTED_ARGS[@]}"
    "${LOGGING_ARGS[@]}"
    "${TOKENIZER_ARGS[@]}"
    "${DATA_ARGS[@]}"
    "${RUN_ARGS[@]}"
    # Recipe flags and SFT_EXTRA_ARGS come last so they override launcher defaults.
    "${MODEL_ARGS[@]}"
)
read -r -a SFT_EXTRA <<< "${SFT_EXTRA_ARGS:-}"
MEGATRON_ARGS+=(${SFT_EXTRA[@]+"${SFT_EXTRA[@]}"})

# --- Install shared Python dependencies inside the container ---
# Serialized into IN_CONTAINER; installs dependencies once under a shared lock.
# shellcheck disable=SC2329
install_python_deps() {
    local pkg=$1 marker=$1/.deps_installed_moe_v2 lock=$1/.install.lockdir install="pip install --quiet" waited=0
    mkdir -p "$pkg"
    # Scratch purge can delete files not read for two weeks while leaving the marker intact.
    if [ -f "$marker" ] && ! PYTHONPATH=$pkg python3 -c "import wandb, omegaconf" >/dev/null 2>&1; then
        echo "install_python_deps: $pkg incomplete (scratch purge?), installing again" >&2
        rm -f "$marker"
    fi
    [ -f "$marker" ] && return 0
    while ! mkdir "$lock" 2>/dev/null; do
        [ -f "$marker" ] && return 0
        [ "$waited" -lt 1800 ] || { echo "install_python_deps: $lock held for 30 min without $marker appearing (stale lock from a killed job? rmdir it)" >&2; return 1; }
        sleep 5; waited=$((waited + 5))
    done
    [ -f "$marker" ] && { rmdir "$lock"; return 0; }
    # Pin uv installs to the container's Python interpreter.
    command -v uv >/dev/null 2>&1 && install="uv pip install --quiet --python $(command -v python3)"
    { $install --target="$pkg" wandb omegaconf \
        && { python3 -c "import emerging_optimizers" 2>/dev/null \
             || $install --no-deps --target="$pkg" 'git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.2.0'; } \
        && touch "$marker"; } || { rmdir "$lock"; return 1; }
    rmdir "$lock"
}

# --- Select cache locations and build the container command ---
# Prefer node-local JIT caches to avoid shared-scratch contention.
if [ "$JITCACHE_LOCAL" = 1 ]; then
    JIT_TRITON_DIR="\$TMPDIR/triton"
    JIT_INDUCTOR_DIR="\$TMPDIR/inductor"
else
    JIT_TRITON_DIR="${JITCACHE_ROOT@Q}/triton/job-${SLURM_JOB_ID:-interactive}/node-\$SLURM_NODEID"
    JIT_INDUCTOR_DIR="${JITCACHE_ROOT@Q}/inductor/job-${SLURM_JOB_ID:-interactive}/node-\$SLURM_NODEID"
fi
if [ -n "$TRITON_TAR" ]; then
    TRITON_SETUP="triton_warm_seed \"\$TRITON_CACHE_DIR\" ${TRITON_TAR@Q} || exit 1"
else
    TRITON_SETUP="mkdir -p \"\$TRITON_CACHE_DIR\""
fi
DG_SETUP=
if [ "$DG_CACHE_LOCAL" = 1 ]; then
    DG_SETUP="export DG_JIT_CACHE_DIR=\$TMPDIR/deep_gemm"
    if [ -n "$DG_CACHE_STORE" ]; then
        DG_SETUP+=$'\n'"dg_cache_seed \"\$DG_JIT_CACHE_DIR\" ${DG_CACHE_STORE@Q}"
    else
        DG_SETUP+=$'\n'"mkdir -p \"\$DG_JIT_CACHE_DIR\""
    fi
fi
IN_CONTAINER="$(declare -f triton_warm_seed dg_kernel_complete dg_cache_seed install_python_deps)
ulimit -c 0
export TMPDIR=${TMPDIR@Q}
export MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT
export RANK=\$SLURM_PROCID WORLD_SIZE=\$SLURM_NTASKS LOCAL_RANK=\$SLURM_LOCALID LOCAL_WORLD_SIZE=$(( ${SLURM_NTASKS:-4} / ${SLURM_NNODES:-1} ))
export PYTHONPATH=${FLA_DIR@Q}:${MEGATRON_LM_DIR@Q}:${PACKAGE_DIR@Q}
${PRELOAD_ENV}${KDA_LEVERS:+export $KDA_LEVERS
}export TRITON_CACHE_DIR=$JIT_TRITON_DIR
export TORCHINDUCTOR_CACHE_DIR=$JIT_INDUCTOR_DIR
export TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0
mkdir -p \"\$TORCHINDUCTOR_CACHE_DIR\" \"\$TMPDIR\"
${TRITON_SETUP}
${DG_SETUP}
cd ${MEGATRON_LM_DIR@Q}
install_python_deps ${PACKAGE_DIR@Q} && python3 pretrain_gpt.py ${MEGATRON_ARGS[*]@Q}"

# --- Print a dry-run preview or prepare the live job ---
if [ -n "${DRY_RUN:-}" ]; then
    print_run_summary dry
    echo "=== Megatron argv (DRY_RUN) ==="; printf '%s\n' "${MEGATRON_ARGS[@]}"
    echo "=== in-container command (DRY_RUN) ==="; echo "$IN_CONTAINER" | sed -n '/^export TMPDIR/,$p'
    exit 0
fi

mkdir -p "$WORK_DIR/runs" "$DATASET_CACHE_DIR" "$PACKAGE_DIR" "$JITCACHE_ROOT" "$TMPDIR" "$CKPT_DIR"
if [ "$NO_SAVE" = 0 ]; then record_lineage; fi

# Export this helper to the one-node FLA prep step.
# shellcheck disable=SC2329
install_fla() {
    local dst=$1 version=$2 gate=$3 tmp=$1.tmp.$$
    # Scratch purge can keep fla/__init__.py while deleting submodules: reinstall unless layers import.
    if [ -f "$dst/fla/__init__.py" ] && ! PYTHONPATH=$dst python3 -c "import fla.layers, fla.ops.kda" >/dev/null 2>&1; then
        echo "install_fla: $dst incomplete (scratch purge?), installing again"
        rm -rf "$dst"
    fi
    if [ ! -f "$dst/fla/__init__.py" ]; then
        rm -rf "$tmp"
        pip install --quiet --no-deps --ignore-installed --target="$tmp" "flash-linear-attention==$version" "fla-core==$version" || return 1
        curl -sfL "$gate" -o "$tmp/fla/ops/kda/gate.py" || return 1
        if ! mv -T "$tmp" "$dst" 2>/dev/null; then
            if [ -f "$dst/fla/__init__.py" ]; then
                rm -rf "$tmp"
            else
                rm -rf "$dst" && mv -T "$tmp" "$dst" || return 1
            fi
        fi
    fi
    PYTHONPATH=$dst python3 -c "import fla; assert fla.__version__.startswith('$version'), 'got fla '+fla.__version__; print('fla', fla.__version__, 'OK')"
}
srun --nodes=1 --ntasks=1 --overlap --network=disable_rdzv_get --environment="$CONTAINER_ENV" \
    bash -c "$(declare -f install_fla build_strtok_shim); install_fla ${FLA_DIR@Q} ${FLA_VERSION@Q} ${FLA_GATE_URL@Q} && build_strtok_shim ${STRTOK_SO@Q}"

# --- Pre-submit a resume job when auto-requeue is enabled ---
# Queue the successor before training to survive job failure or timeout.
training_complete() {
    local marker=$CKPT_DIR/latest_checkpointed_iteration.txt iter
    [ -n "$TOTAL_ITERS" ] || return 1
    [ -f "$marker" ] || return 1
    iter=$(tr -dc '0-9' < "$marker"); [ -n "$iter" ] || return 1
    [ "$iter" -ge "$TOTAL_ITERS" ]
}
REQUEUE_JOBID=""
if [ "$AUTO_REQUEUE" = 1 ] && [ "$REQUEUE_COUNT" -lt "$MAX_REQUEUES" ] && ! training_complete; then
    REQUEUE_TIME=${REQUEUE_TIME:-$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | tr -d ' ' || true)}
    REQUEUE_EXIT_EXPORT=""
    if [ -n "$REQUEUE_TIME" ] && [ "$REQUEUE_TIME" != "UNLIMITED" ]; then
        _requeue_mins=$(slurm_time_mins "$REQUEUE_TIME")
        REQUEUE_EXIT_MINS=$(( _requeue_mins - 15 ))
        [ "$REQUEUE_EXIT_MINS" -gt 0 ] || { echo "ERROR: REQUEUE_TIME ($REQUEUE_TIME) is too short (REQUEUE_EXIT_MINS=$REQUEUE_EXIT_MINS <= 0)" >&2; exit 1; }
        REQUEUE_EXIT_EXPORT=",EXIT_DURATION_MINS=$REQUEUE_EXIT_MINS"
    fi
    REQUEUE_JOBID=$(sbatch --parsable \
        --dependency=afterany:"$SLURM_JOB_ID",singleton \
        --nodes="$SLURM_NNODES" ${REQUEUE_TIME:+--time="$REQUEUE_TIME"} --job-name="$SLURM_JOB_NAME" \
        ${SLURM_JOB_ACCOUNT:+--account="$SLURM_JOB_ACCOUNT"} --partition="$SLURM_JOB_PARTITION" \
        ${SLURM_JOB_QOS:+--qos="$SLURM_JOB_QOS"} \
        --chdir="$SLURM_SUBMIT_DIR" --output="$SFT_LOG_PATTERN" \
        --export=ALL,AUTO_REQUEUE=1,TOTAL_ITERS="$TOTAL_ITERS",MAX_REQUEUES="$MAX_REQUEUES",REQUEUE_COUNT=$(( REQUEUE_COUNT + 1 )),MASTER_PORT=$(( 20000 + RANDOM % 20000 ))${REQUEUE_EXIT_EXPORT} \
        "$SELF" "${RESUME_ARGS[@]}") || REQUEUE_JOBID=""
    if [ -n "$REQUEUE_JOBID" ]; then
        echo "auto-requeue: pre-submitted job $REQUEUE_JOBID (afterany:$SLURM_JOB_ID, link $(( REQUEUE_COUNT + 1 ))/$MAX_REQUEUES)"
    else
        echo "WARNING: auto-requeue: sbatch failed; this job trains without a successor (resubmit by hand when it ends)"
    fi
fi

# --- Start optional hang diagnostics and run training ---
print_run_summary run

CATCHER_PID=""
if [ "$HANG_CATCHER" = 1 ] && [ -f "$BACKEND_DIR/lib/hang-catcher.sh" ]; then
    JOB_LOG=$(scontrol show job "${SLURM_JOB_ID:-}" 2>/dev/null | sed -n 's/^ *StdOut=//p' | head -1 || true)
    if [ -f "$JOB_LOG" ]; then
        CATCHER_EP_GROUP="$EP" bash "$BACKEND_DIR/lib/hang-catcher.sh" watch "$JOB_LOG" "$(dirname "$JOB_LOG")/hangdump-$SLURM_JOB_ID" </dev/null >/dev/null 2>&1 &
        CATCHER_PID=$!
        trap '[ -z "${CATCHER_PID:-}" ] || kill "$CATCHER_PID" 2>/dev/null || true' EXIT
        echo "HANGCATCH: watching $JOB_LOG (dumps go to $(dirname "$JOB_LOG")/hangdump-$SLURM_JOB_ID)"
    else
        echo "WARNING: HANG_CATCHER=1 could not resolve job log (JOB_LOG='${JOB_LOG:-}')"
    fi
fi
SRUN_RC=0
srun -lu --mpi=pmix --network=disable_rdzv_get \
    --environment="$CONTAINER_ENV" \
    --cpus-per-task "$SLURM_CPUS_PER_TASK" --wait 120 \
    bash -c "$IN_CONTAINER" || SRUN_RC=$?
[ -z "$CATCHER_PID" ] || kill "$CATCHER_PID" 2>/dev/null || true

echo "END TIME: $(date) (srun exit code $SRUN_RC)"

# --- Remove temporary caches and settle the pending successor ---
[ "${KEEP_JITCACHE:-0}" = 1 ] || rm -rf "$JITCACHE_ROOT/triton/job-${SLURM_JOB_ID:-interactive}" "$JITCACHE_ROOT/inductor/job-${SLURM_JOB_ID:-interactive}"
rm -rf "$TMPDIR"

if [ -n "$REQUEUE_JOBID" ]; then
    if training_complete; then
        echo "auto-requeue: iteration budget reached, cancelling pending job $REQUEUE_JOBID"; scancel "$REQUEUE_JOBID" || true
    else
        echo "auto-requeue: training incomplete, pending job $REQUEUE_JOBID will resume"
    fi
fi
exit "$SRUN_RC"
