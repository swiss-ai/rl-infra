#!/bin/bash
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=36
#SBATCH --mem=800G
#SBATCH --dependency=singleton   # serialize jobs with this name
#SBATCH --no-requeue             # successors are separate jobs

# The SFT job of the megatron-sft backend, submitted by launch.sh (nodes, time, account, partition, name and logs come
# from there, every setting below from its environment). It tracks Raphael Kreft's Apertus 2 SFT launcher
# (SwissAI-pretrain, apertus-2/sft/sft-chonk.sh on branch ap2-sft, e520778) with the model factored out into YAML:
# architecture flags come from the recipe (MODEL_ARGS_FILE, one flag and its value per line), and the training,
# optimizer, learning-rate schedule, validation and SFT runtime settings come from here. First launch starts from the
# base checkpoint; the same run name again resumes its SFT checkpoint. AUTO_REQUEUE=1 with TOTAL_ITERS chains
# successor jobs.

set -euo pipefail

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

need() { local v; for v in "$@"; do [ -n "${!v:-}" ] || { echo "ERROR: $v is not set (launch through run.sh / backends/megatron-sft/launch.sh)"; exit 1; }; done; }
need MEGATRON_LM_DIR CONTAINER_ENV TOKENIZER_MODEL WORK_DIR CACHE_DIR EXP_NAME CKPT_DIR BASE_CKPT_DIR SFT_DATA_ROOT \
     MODEL_ARGS_FILE SEQ_LEN MBS GBS TP PP EP CP EPOCHS LR MLR GAINS_LR MIN_LR FLA_VERSION FLA_GATE_URL
DATASET_CACHE_DIR=${DATASET_CACHE_DIR:-$CACHE_DIR/dataset}
BASE_CKPT_ITER=${BASE_CKPT_ITER:-}
SFT_DATA_GLOB=${SFT_DATA_GLOB:-tokens}                      # prefix glob under SFT_DATA_ROOT, without .bin/.idx
SFT_DATA_DEPTH=${SFT_DATA_DEPTH:-1}                         # 2 also finds <root>/<dataset>/<glob>.bin
[[ "$SFT_DATA_DEPTH" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: SFT_DATA_DEPTH must be a positive integer (got '$SFT_DATA_DEPTH')"; exit 1; }
LOSS_MASK=${LOSS_MASK:-auto}                                # auto | on | off
CP_IMPL=${CP_IMPL:-kcp}                                     # KDA context parallelism: kcp or a2a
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
PACKAGE_DIR=$CACHE_DIR/packages                             # wandb, omegaconf (+ emerging_optimizers if the image lacks it)
FLA_DIR=$CACHE_DIR/packages-fla-$FLA_VERSION-$(printf '%s' "$FLA_GATE_URL" | md5sum | cut -c1-8)   # FLA ahead of the container's
JITCACHE_ROOT=$CACHE_DIR/jitcache                           # per-node Triton/inductor caches

# Model: the recipe's architecture flags, one flag and its values per line (values without spaces).
MODEL_ARGS=()
while read -r -a parts; do
    [ ${#parts[@]} -gt 0 ] && MODEL_ARGS+=("${parts[@]}")
done < "$MODEL_ARGS_FILE"

# EPOCHS counts full dataset passes; Megatron derives train_iters after packing.
SEED=${SEED:-42}                                 # shuffles conversations before packing and the packs every epoch
PACK=${PACK:-1}                                  # pack whole conversations into THD samples
PACKING_STRATEGY=${PACKING_STRATEGY:-bfd}
MAX_DOCS_PER_BIN=${MAX_DOCS_PER_BIN:-64}
SAVE_INTERVAL=${SAVE_INTERVAL:-250}
NO_SAVE=${NO_SAVE:-0}                            # 1: write no checkpoints (benchmark and test runs); not with AUTO_REQUEUE=1
case "$NO_SAVE" in 0|1) ;; *) echo "ERROR: NO_SAVE must be 0 or 1 (got '$NO_SAVE')"; exit 1 ;; esac
[ "$NO_SAVE" = 0 ] || [ "${AUTO_REQUEUE:-0}" = 0 ] || { echo "ERROR: NO_SAVE=1 leaves nothing to resume; do not combine it with AUTO_REQUEUE=1"; exit 1; }
EXIT_DURATION_MINS=${EXIT_DURATION_MINS:-705}    # exit cleanly before the job's time limit
DIST_TIMEOUT_MIN=${DIST_TIMEOUT_MIN:-60}         # survives the first-run dataset index build
# Validation data and mode (lib/validation.lib.sh).
configure_validation 0
# Screening budget: stop and save at iteration EXIT_ITERS; the LR schedule still spans EPOCHS.
EXIT_ITERS=${EXIT_ITERS:-}
[[ -z "$EXIT_ITERS" || "$EXIT_ITERS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: EXIT_ITERS must be a positive integer (got '$EXIT_ITERS')"; exit 1; }

# TOTAL_ITERS is the logged SFT iteration total; it only controls chaining.
AUTO_REQUEUE=${AUTO_REQUEUE:-0}
TOTAL_ITERS=${TOTAL_ITERS:-}
MAX_REQUEUES=${MAX_REQUEUES:-20}
REQUEUE_COUNT=${REQUEUE_COUNT:-0}                # set by the chain itself, not by hand
CKPT_STAGING=${CKPT_STAGING:-streamed}           # pinned | streamed
HANG_CATCHER=${HANG_CATCHER:-0}                  # 1: watch log with lib/hang-catcher.sh on UCCL/DeepEP hangs
JITCACHE_LOCAL=${JITCACHE_LOCAL:-1}              # 1: node-local $TMPDIR/{triton,inductor}; 0: shared scratch
DG_CACHE_LOCAL=${DG_CACHE_LOCAL:-1}              # 1: node-local $TMPDIR/deep_gemm; 0: image default ($HOME/.deep_gemm)
TRITON_TAR=${TRITON_TAR:-}                       # opt-in read-only Triton cache archive to seed on local rank 0
DG_CACHE_STORE=${DG_CACHE_STORE:-}               # opt-in read-only DeepGEMM kernel store to seed on local rank 0

ROUTER_LR=${ROUTER_LR:-}                         # MoE router weights; unset = MLR, 0 freezes them (gains still train)
QB_EMA=${QB_EMA:-0.9}                            # quantile-balancing threshold EMA; 0.9 as chonk (QB-EMA ablation, 2026-11-10)
LR_DECAY_ITERS=${LR_DECAY_ITERS:-}               # LR schedule length (warm-up = LR_WARMUP_FRACTION of it); unset = the whole run
[[ -z "$LR_DECAY_ITERS" || "$LR_DECAY_ITERS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: LR_DECAY_ITERS must be a positive integer (got '$LR_DECAY_ITERS')"; exit 1; }
# Fractional warm-up adapts to the derived training length.
LR_WARMUP_FRACTION=${LR_WARMUP_FRACTION:-0.03}

HYPERSPHERE_PRESERVE_INIT=${HYPERSPHERE_PRESERVE_INIT:-1}
MUON_LOG=${MUON_LOG:-0}                          # 1 adds Muon diagnostics, which currently hit a TorchDynamo recompile limit
MUON_LOG_INTERVAL=${MUON_LOG_INTERVAL:-5}

echo "START TIME: $(date)"

# Validate requeue and batch/parallelism settings.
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
# Megatron draws the expert-parallel groups from the TP x CP x DP ranks of a pipeline stage (expert TP 1).
[ $(( TP * CP * DP % EP )) -eq 0 ]    || { echo "ERROR: EP=$EP does not divide TP x CP x DP = $(( TP * CP * DP )); change EP or the node count"; exit 1; }
[ $(( GBS % (MBS * DP) )) -eq 0 ]     || { echo "ERROR: --ap-sft-epochs needs GBS ($GBS) divisible by MBS ($MBS) x DP ($DP) = $(( MBS * DP ))"; exit 1; }
if [ -n "$PP_LAYOUT" ] && [ "$PP" -gt 1 ]; then
    # Interleaved pipeline schedules (PP_LAYOUT) need at least PP micro-batches per rank.
    [ $(( GBS / (MBS * DP) )) -ge "$PP" ] \
        || { echo "ERROR: $(( GBS / (MBS * DP) )) micro-batches/rank < PP=$PP; use fewer nodes or a larger GBS"; exit 1; }
fi

# Environment shared by all tasks.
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
# libfabric 2.6.0 uses strtok concurrently during multi-node CXI setup.
STRTOK_SHIM=${STRTOK_SHIM:-1}
case "$STRTOK_SHIM" in 0|1) ;; *) echo "ERROR: STRTOK_SHIM must be 0 or 1 (got '$STRTOK_SHIM')"; exit 1 ;; esac
CONTAINER_IMAGE=$(sed -n 's/^image *= *"\([^"]*\)".*/\1/p' "$CONTAINER_ENV" | head -1)
STRTOK_SO=
if [ "$STRTOK_SHIM" = 1 ] && [ "${SLURM_NNODES:-${NODES:-1}}" -gt 1 ]; then
    STRTOK_TAG=$(basename "$CONTAINER_ENV" .toml)-$(printf '%s' "${CONTAINER_IMAGE:-$CONTAINER_ENV}" | md5sum | cut -c1-8)
    STRTOK_SO=${FIX_DIR:-$CACHE_DIR/image-fixes/$STRTOK_TAG}/libstrtok_tls.so
fi
# Remove a host venv that would leak invalid paths into the container.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    echo "env  dropping leaked VIRTUAL_ENV=$VIRTUAL_ENV from the job environment"
    PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd: -)
    export PATH
    unset VIRTUAL_ENV
fi
# Prevent core dumps (a crashed rank writes ~60 GB). Slurm need not propagate the core limit to the tasks
# (PropagateResourceLimitsExcept), so IN_CONTAINER sets it again.
ulimit -c 0

if [ -z "${DRY_RUN:-}" ]; then
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1 || true)
    [ -n "$MASTER_ADDR" ] || { echo "ERROR: could not resolve the first node of $SLURM_JOB_NODELIST"; exit 1; }
else
    MASTER_ADDR=$(hostname)
fi
export MASTER_ADDR
export MASTER_PORT=${MASTER_PORT:-25678}

# Megatron arguments.
TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    --main-grads-dtype fp32
)

SEQUENCE_ARGS=(
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
)

SFT_ARGS=(
    --ap-sft
    --calculate-per-token-loss          # required by --ap-sft: loss = sum(w * CE) / count(w > 0)
    --ap-sft-epochs $EPOCHS
    --ap-sft-report-assistant-loss      # unweighted CE over Apertus output targets, reported next to lm loss
)
if [ "$PACK" = 1 ]; then
    SFT_ARGS+=(
        --ap-sft-pack-samples
        --ap-sft-packing-strategy "$PACKING_STRATEGY"
        --max-docs-per-bin-sft $MAX_DOCS_PER_BIN
    )
fi

TRAINING_ARGS=(
    --micro-batch-size $MBS
    --global-batch-size $GBS
    --exit-duration-in-mins $EXIT_DURATION_MINS
    --log-interval 1
    --eval-iters $EVAL_ITERS
    --eval-interval $EVAL_INTERVAL
    --optimizer md_decoupling
    --dataloader-type single            # required by --ap-sft-epochs
    --manual-gc
    --manual-gc-interval 100
    --log-memory-interval 20
    --log-device-memory-used
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --no-create-attention-mask-in-dataloader
    --distributed-timeout-minutes $DIST_TIMEOUT_MIN
    # Rerun steps whose gradient norm exceeds the threshold.
    --no-check-for-nan-in-loss-and-grad
    --check-grad-norm
    --check-grad-norm-threshold 5.0
    --recompute-granularity selective
    --recompute-modules qkv_fine        # selective recompute of the KDA preparation after in_proj
)

REGULARIZATION_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --weight-decay 0.0
    --adam-beta1 0.9
    --adam-beta2 0.95
)

# MD/Muon requires the layer-wise optimizer; keep overlap-param-gather off.
OPTIMIZER_ARGS=(
    --matrix-lr $MLR
    --gains-lr $GAINS_LR
    --min-lr-mode absolute              # every group floors at --min-lr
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
# Fresh gains preserve loaded magnitudes; resume restores saved gains.
if [ "$HYPERSPHERE_PRESERVE_INIT" = 1 ]; then
    OPTIMIZER_ARGS+=(--hypersphere-preserve-init)
fi
if [ "$MUON_LOG" = 1 ]; then
    OPTIMIZER_ARGS+=(
        --log-muon-gains
        --log-muon-sparsity
        --log-muon-per-layer
        --muon-sparsity-thresholds 1e-8 1e-12
        --muon-log-interval $MUON_LOG_INTERVAL
    )
fi

# Ablation dials; an unset ROUTER_LR keeps Megatron's default.
if [ -n "$ROUTER_LR" ]; then OPTIMIZER_ARGS+=(--router-lr "$ROUTER_LR"); fi
if [ -n "$QB_EMA" ]; then MODEL_ARGS+=(--moe-router-quantile-balancing-ema "$QB_EMA"); fi

LEARNING_RATE_ARGS=(
    --lr $LR
    --min-lr $MIN_LR
    --lr-decay-style cosine
    --lr-warmup-fraction $LR_WARMUP_FRACTION
    # Unset decay length follows the derived train_iters.
)
if [ -n "$LR_DECAY_ITERS" ]; then LEARNING_RATE_ARGS+=(--lr-decay-iters "$LR_DECAY_ITERS"); fi

INITIALIZATION_ARGS=(
    --seed $SEED
)

MIXED_PRECISION_ARGS=(
    --bf16
)

DISTRIBUTED_ARGS=(
    --tensor-model-parallel-size $TP
    --pipeline-model-parallel-size $PP
    --context-parallel-size $CP
    --expert-model-parallel-size $EP
)
if [ "$CP" -gt 1 ]; then
    DISTRIBUTED_ARGS+=(--linear-attention-cp-impl "$CP_IMPL")
fi
# TP > 1 also splits the activations along the sequence (MegaChonk: TP2, as in its pretraining).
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

# Read matching data prefixes in stable order; use an argument file above 256 prefixes.
mapfile -t DATA_PATH_LIST < <(find -L "${SFT_DATA_ROOT%/}" -maxdepth "$SFT_DATA_DEPTH" -type f -name "${SFT_DATA_GLOB}.bin" | sed -E 's/\.bin$//' | LC_ALL=C sort -u)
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
build_data_args
DATA_ARGS+=(
    --data-cache-path "$DATASET_CACHE_DIR"
    --num-workers "${NUM_WORKERS:-1}"          # NUM_WORKERS: data-loader processes per rank
)

RUN_ARGS=(--load "$CKPT_DIR")
# Stop rather than train from random weights when nothing loads, unless random weights are asked for (BASE_CKPT_DIR=none).
[ "$BASE_CKPT_DIR" = none ] || RUN_ARGS+=(--exit-on-missing-checkpoint)
[ "$NO_SAVE" = 1 ] || RUN_ARGS+=(--save "$CKPT_DIR" --save-interval $SAVE_INTERVAL)
RUN_ARGS+=(
    --ckpt-format torch_dist
    --ckpt-fully-parallel-load          # each rank reads only its own shards on load
    --ckpt-staging "$CKPT_STAGING"
)
# TIMING_LOG_LEVEL=1|2: per-step timers (batch-generator, forward-backward, optimizer), min/max over ranks.
[ -z "${TIMING_LOG_LEVEL:-}" ] || RUN_ARGS+=(--timing-log-level "$TIMING_LOG_LEVEL" --timing-log-option minmax)
if [ -n "$EXIT_ITERS" ]; then
    [ "$AUTO_REQUEUE" = 0 ] || { echo "ERROR: EXIT_ITERS ends the run early; do not combine it with AUTO_REQUEUE=1"; exit 1; }
    RUN_ARGS+=(--exit-interval "$EXIT_ITERS")
fi
if [ -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
    RESUME_FROM="$CKPT_DIR ($(tr -dc '0-9' < "$CKPT_DIR/latest_checkpointed_iteration.txt"))"
elif [ "$BASE_CKPT_DIR" = none ]; then
    # BASE_CKPT_DIR=none: random weights, for a shallow debug copy of a recipe (SFT_EXTRA_ARGS --num-layers ...).
    RESUME_FROM="random init (BASE_CKPT_DIR=none)"
else
    # A folder with latest_checkpointed_iteration.txt, or a pinned base_iteration whose iter_<N> exists (a checkpoint
    # dump without a tracker file, such as the MegaChonk pretraining folder).
    [ -f "$BASE_CKPT_DIR/latest_checkpointed_iteration.txt" ] \
        || { [ -n "$BASE_CKPT_ITER" ] && [ -d "$BASE_CKPT_DIR/iter_$(printf %07d "$BASE_CKPT_ITER")" ]; } \
        || { echo "ERROR: no Megatron checkpoint under BASE_CKPT_DIR=$BASE_CKPT_DIR (no tracker file, no iter_<base_iteration>)"; exit 1; }
    RESUME_FROM="base: $BASE_CKPT_DIR (${BASE_CKPT_ITER:-$(tr -dc '0-9' < "$BASE_CKPT_DIR/latest_checkpointed_iteration.txt")})"
    if [ ! -f "$BASE_CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
        # Megatron finds a --pretrained-checkpoint folder only by its tracker file (checkpoint_exists), whatever
        # --ckpt-step says: load the pinned iteration through a folder with a tracker file and a link to iter_<N>.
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
# W&B when WANDB_PROJECT is set and the key file is readable; the key is read here, in the job, and never printed.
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
    # The recipe's flags (architecture, and any launcher default it replaces, e.g. --recompute-modules), last.
    "${MODEL_ARGS[@]}"
)
# Extra Megatron flags of the site or the launch (SFT_EXTRA_ARGS, space-separated), last so that they win.
read -r -a SFT_EXTRA <<< "${SFT_EXTRA_ARGS:-}"
MEGATRON_ARGS+=(${SFT_EXTRA[@]+"${SFT_EXTRA[@]}"})

# Local rank 0 seeds opt-in read-only Triton/DeepGEMM caches; other ranks wait.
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
dg_cache_seed() {
    local dest=$1/cache store=$2 stamp=$1/.dg_seed_done k
    [ -d "$store" ] || { echo "[deep-gemm] no store at $store -- cold start" >&2; mkdir -p "$dest"; return 0; }
    if [ "${SLURM_LOCALID:-0}" = 0 ]; then
        mkdir -p "$dest"
        for k in "$store"/kernel.*; do
            dg_kernel_complete "$k" && [ ! -e "$dest/${k##*/}" ] || continue
            cp -a "$k" "$dest/.${k##*/}" 2>/dev/null && mv -T "$dest/.${k##*/}" "$dest/${k##*/}" 2>/dev/null
            rm -rf "$dest/.${k##*/}"
        done
        echo "[deep-gemm] seeded $dest from $store ($(find "$dest" -mindepth 1 -maxdepth 1 -name 'kernel.*' | wc -l) kernels)" >&2
        : > "$stamp"
    else
        for _ in $(seq 1 300); do [ -f "$stamp" ] && break; sleep 1; done
        [ -f "$stamp" ] || echo "[deep-gemm] localid=$SLURM_LOCALID timed out waiting for the seed -- proceeding" >&2
    fi
}

# Install missing container packages once per allocation, under a lock.
install_python_deps() {
    local pkg=$1 marker=$1/.deps_installed_moe_v2 lock=$1/.install.lockdir install="pip install --quiet" waited=0
    mkdir -p "$pkg"
    [ -f "$marker" ] && return 0
    while ! mkdir "$lock" 2>/dev/null; do
        [ -f "$marker" ] && return 0
        [ "$waited" -lt 1800 ] || { echo "install_python_deps: $lock held for 30 min without $marker appearing (stale lock from a killed job? rmdir it)" >&2; return 1; }
        sleep 5; waited=$((waited + 5))
    done
    [ -f "$marker" ] && { rmdir "$lock"; return 0; }
    # uv picks its own newest Python unless told: target the container interpreter (else cpython-314 wheels).
    command -v uv >/dev/null 2>&1 && install="uv pip install --quiet --python $(command -v python3)"
    { $install --target="$pkg" wandb omegaconf \
        && { python3 -c "import emerging_optimizers" 2>/dev/null \
             || $install --no-deps --target="$pkg" 'git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.2.0'; } \
        && touch "$marker"; } || { rmdir "$lock"; return 1; }
    rmdir "$lock"
}

if [ "$JITCACHE_LOCAL" = 1 ]; then
    JIT_TRITON_DIR='$TMPDIR/triton'
    JIT_INDUCTOR_DIR='$TMPDIR/inductor'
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
PRELOAD_ENV=
[ -z "$STRTOK_SO" ] || PRELOAD_ENV="export LD_PRELOAD=${STRTOK_SO@Q}\${LD_PRELOAD:+:\$LD_PRELOAD}
"
# Expand host paths now; escaped SLURM/TMPDIR variables resolve inside each task.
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

if [ -n "${DRY_RUN:-}" ]; then
    echo "DATA:      ${#DATA_PATH_LIST[@]} prefix(es) under $SFT_DATA_ROOT (glob ${SFT_DATA_GLOB}, depth ${SFT_DATA_DEPTH})"
    echo "LOSSMASK:  $LOSS_MASK"
    echo "VALIDATE:  $(describe_validation)"
    echo "LOAD:      $RESUME_FROM"
    [ "$NO_SAVE" = 0 ] || echo "SAVE:      off (NO_SAVE=1)"
    echo "PARALLEL:  ${NODES:-?} nodes ($GPUS GPUs) | TP$TP PP$PP EP$EP CP$CP -> DP=$DP | MBS$MBS GBS$GBS x $EPOCHS epoch(s)"
    [ -z "$PP_LAYOUT" ] || [ "$PP" -le 1 ] || echo "PP_LAYOUT: $PP_LAYOUT"
    echo "RUNTIME:   CKPT_STAGING=$CKPT_STAGING | STRTOK_SHIM=$STRTOK_SHIM${STRTOK_SO:+ ($STRTOK_SO)} | JITCACHE_LOCAL=$JITCACHE_LOCAL DG_CACHE_LOCAL=$DG_CACHE_LOCAL | HANG_CATCHER=$HANG_CATCHER"
    echo "KDA:       ${KDA_LEVERS:-(none)}"
    echo "=== Megatron argv (DRY_RUN) ==="; printf '%s\n' "${MEGATRON_ARGS[@]}"
    echo "=== in-container command (DRY_RUN) ==="; echo "$IN_CONTAINER" | sed -n '/^export TMPDIR/,$p'
    exit 0
fi

mkdir -p "$WORK_DIR/runs" "$DATASET_CACHE_DIR" "$PACKAGE_DIR" "$JITCACHE_ROOT" "$TMPDIR" "$CKPT_DIR"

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
if [ "$NO_SAVE" = 0 ]; then record_lineage; fi

# Install FLA and the Swiss AI KDA gate kernel atomically.
install_fla() {   # runs inside the container on one node; $1 = FLA_DIR, $2 = FLA version, $3 = gate.py URL
    local dst=$1 version=$2 gate=$3 tmp=$1.tmp.$$
    if [ ! -f "$dst/fla/__init__.py" ]; then
        rm -rf "$tmp"
        pip install --quiet --no-deps --ignore-installed --target="$tmp" "flash-linear-attention==$version" "fla-core==$version" || return 1
        curl -sfL "$gate" -o "$tmp/fla/ops/kda/gate.py" || return 1
        if ! mv -T "$tmp" "$dst" 2>/dev/null; then
            if [ -f "$dst/fla/__init__.py" ]; then
                rm -rf "$tmp"  # Another job finished first.
            else
                rm -rf "$dst" && mv -T "$tmp" "$dst" || return 1
            fi
        fi
    fi
    PYTHONPATH=$dst python3 -c "import fla; assert fla.__version__.startswith('$version'), 'got fla '+fla.__version__; print('fla', fla.__version__, 'OK')"
}
build_strtok_shim() {
    local so=$1 tmp
    [ -n "$so" ] && [ ! -f "$so" ] || return 0
    mkdir -p "$(dirname "$so")" || return 1
    tmp=$(mktemp "$so.XXXXXXXX") || return 1
    printf '%s\n' '#define _GNU_SOURCE' '#include <string.h>' 'static __thread char *strtok_tls_save;' \
        'char *strtok(char *s, const char *delim) { return strtok_r(s, delim, &strtok_tls_save); }' \
        | gcc -O2 -shared -fPIC -x c -o "$tmp" - && mv "$tmp" "$so" || { rm -f "$tmp"; echo "ERROR: building $so failed"; return 1; }
}
srun --nodes=1 --ntasks=1 --overlap --network=disable_rdzv_get --environment="$CONTAINER_ENV" \
    bash -c "$(declare -f install_fla build_strtok_shim); install_fla ${FLA_DIR@Q} ${FLA_VERSION@Q} ${FLA_GATE_URL@Q} && build_strtok_shim ${STRTOK_SO@Q}"

# Queue the successor before training so it survives a crash or timeout.
training_complete() {
    local marker=$CKPT_DIR/latest_checkpointed_iteration.txt iter
    [ -n "$TOTAL_ITERS" ] || return 1
    [ -f "$marker" ] || return 1
    iter=$(tr -dc '0-9' < "$marker"); [ -n "$iter" ] || return 1
    [ "$iter" -ge "$TOTAL_ITERS" ]
}
slurm_time_mins() {  # Slurm time (MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS) -> whole minutes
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

echo "EXP_NAME:  $EXP_NAME"
echo "CKPT_DIR:  $CKPT_DIR"
echo "LOAD:      $RESUME_FROM"
echo "DATA:      ${#DATA_PATH_LIST[@]} prefix(es) under $SFT_DATA_ROOT (glob ${SFT_DATA_GLOB}, depth ${SFT_DATA_DEPTH})"
echo "LOSSMASK:  $LOSS_MASK"
echo "VALIDATE:  $(describe_validation)"
[ "$NO_SAVE" = 0 ] || echo "SAVE:      off (NO_SAVE=1)"
echo "MEGATRON:  $MEGATRON_LM_DIR @ $(git -C "$MEGATRON_LM_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "CONTAINER: $CONTAINER_ENV"
echo "NODES:     $SLURM_NNODES ($SLURM_NTASKS GPUs) | TP$TP PP$PP EP$EP CP$CP -> DP=$DP | MBS$MBS GBS$GBS x $EPOCHS epoch(s)"
[ -z "$PP_LAYOUT" ] || [ "$PP" -le 1 ] || echo "PP_LAYOUT: $PP_LAYOUT"
echo "RUNTIME:   CKPT_STAGING=$CKPT_STAGING | STRTOK_SHIM=$STRTOK_SHIM${STRTOK_SO:+ ($STRTOK_SO)} | JITCACHE_LOCAL=$JITCACHE_LOCAL DG_CACHE_LOCAL=$DG_CACHE_LOCAL | HANG_CATCHER=$HANG_CATCHER"
echo "CMD:       python3 pretrain_gpt.py ${MEGATRON_ARGS[*]@Q}"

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
