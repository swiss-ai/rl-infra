#!/bin/bash
# EMA of a Megatron SFT/NTP run's checkpoints, the stand-in for the LR decay of a constant-LR run (lr.schedule:
# constant). Recipe of swiss-ai/apertus-program#1395 (Andres Nowak, MegaChonk): plain fp32 bias-corrected EMA,
# alpha 0.1 at a stride of 100 steps, no sphere reprojection (reprojection was worse), router state averaged
# (no measurable effect); about 7 % lower uncheatable BPB than the unmerged checkpoint in the middle of the decay.
# Merged with Megatron-LM-MoE tools/checkpoint/merge.py (swiss-ai/Megatron-LM-MoE#49, MERGE_COMMIT), cloned once.
# backends/megatron-sft/launch.sh calls this after submitting a run whose task sets ema.alpha; by hand:
#   CKPT=<run's checkpoint folder> [EMA_ALPHA=0.1] [EMA_START=<first iteration>] [EMA_END=<last iteration>] \
#       [EMA_STRIDE=<every n-th checkpoint>] [EMA_FP32=0] [EMA_OUT=<folder>] [AFTER=<job id>] \
#       bash shared/sft-checkpoint/ema.sh
# Output: EMA_OUT (default <CKPT>-ema<alpha>[-s<start>][-to<end>][-k<stride>][-fp32]), a checkpoint root with its
# tracker file at the last merged iteration, bf16 by default (EMA_FP32=1 keeps fp32), without optimizer state:
# export it for RL (export_kda.sh). Continued training goes on from CKPT, the raw checkpoints with their optimizer
# state, not from the EMA.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
# shellcheck disable=SC2034
BACKEND_DIR="${ROOT}/backends/megatron-sft"
# shellcheck source=/dev/null
source "${ROOT}/sites/load.sh" && rl_infra_load

: "${CKPT:?CKPT=<checkpoint folder of the run>}"
CKPT="${CKPT%/}"
EMA_ALPHA="${EMA_ALPHA:-0.1}"
EMA_START="${EMA_START:-0}"
EMA_END="${EMA_END:-}"
EMA_STRIDE="${EMA_STRIDE:-1}"
EMA_FP32="${EMA_FP32:-0}"

if ! [[ "${EMA_ALPHA}" =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$ ]] \
    || ! awk -v a="${EMA_ALPHA}" 'BEGIN { exit !(a > 0 && a <= 1) }'; then
    echo "ERROR: EMA_ALPHA must be a number in (0, 1] (got '${EMA_ALPHA}')" >&2; exit 1
fi
[[ "${EMA_START}" =~ ^[0-9]+$ ]] || { echo "ERROR: EMA_START must be a non-negative integer (got '${EMA_START}')" >&2; exit 1; }
EMA_START=$((10#${EMA_START}))
if [[ -n "${EMA_END}" ]]; then
    [[ "${EMA_END}" =~ ^[0-9]+$ ]] || { echo "ERROR: EMA_END must be a non-negative integer (got '${EMA_END}')" >&2; exit 1; }
    EMA_END=$((10#${EMA_END}))
    (( EMA_END >= EMA_START )) || { echo "ERROR: EMA_END (${EMA_END}) < EMA_START (${EMA_START})" >&2; exit 1; }
fi
[[ "${EMA_STRIDE}" =~ ^[0-9]+$ ]] || { echo "ERROR: EMA_STRIDE must be a positive integer (got '${EMA_STRIDE}')" >&2; exit 1; }
EMA_STRIDE=$((10#${EMA_STRIDE}))
(( EMA_STRIDE >= 1 )) || { echo "ERROR: EMA_STRIDE must be >= 1 (got '${EMA_STRIDE}')" >&2; exit 1; }
case "${EMA_FP32}" in 0|1) ;; *) echo "ERROR: EMA_FP32 must be 0 or 1 (got '${EMA_FP32}')" >&2; exit 1 ;; esac

if [[ -z "${EMA_OUT:-}" ]]; then
    EMA_OUT="${CKPT}-ema${EMA_ALPHA}"
    (( EMA_START > 0 )) && EMA_OUT+="-s${EMA_START}"
    [[ -n "${EMA_END}" ]] && EMA_OUT+="-to${EMA_END}"
    (( EMA_STRIDE > 1 )) && EMA_OUT+="-k${EMA_STRIDE}"
    [[ "${EMA_FP32}" == 1 ]] && EMA_OUT+="-fp32"
fi
EMA_OUT="${EMA_OUT%/}"

if [[ -e "${EMA_OUT}/latest_checkpointed_iteration.txt" || -e "${EMA_OUT}/release" ]] \
    || compgen -G "${EMA_OUT}/iter_[0-9]*" >/dev/null 2>&1; then
    echo "ERROR: ${EMA_OUT} already holds checkpoint output; set EMA_OUT to a new folder" >&2
    exit 1
fi

MERGE_COMMIT="${MERGE_COMMIT:-b589136774e4aca989dc059976e3a3a7c4287485}"
MERGE_DIR="${MERGE_DIR:-${PROJECTS_DIR}/megatron-lm-moe-merge-${MERGE_COMMIT:0:9}}"
_CLONE_TMP=""
trap '[[ -z "${_CLONE_TMP:-}" ]] || rm -rf "${_CLONE_TMP}"' EXIT
if [[ ! -d "${MERGE_DIR}/.git" ]]; then
    mkdir -p "$(dirname "${MERGE_DIR}")"
    _CLONE_TMP="$(mktemp -d "${MERGE_DIR}.clone.XXXXXX")"
    git clone -q --filter=blob:none --no-checkout "${MEGATRON_SFT_URL}" "${_CLONE_TMP}"
    git -C "${_CLONE_TMP}" cat-file -e "${MERGE_COMMIT}^{commit}" 2>/dev/null \
        || git -C "${_CLONE_TMP}" fetch -q origin "${MERGE_COMMIT}"
    git -C "${_CLONE_TMP}" -c advice.detachedHead=false checkout -q "${MERGE_COMMIT}"
    if mv -T "${_CLONE_TMP}" "${MERGE_DIR}" 2>/dev/null || { [[ ! -e "${MERGE_DIR}" ]] && mv "${_CLONE_TMP}" "${MERGE_DIR}" 2>/dev/null; }; then
        _CLONE_TMP=""
    else
        rm -rf "${_CLONE_TMP}"; _CLONE_TMP=""
        [[ -d "${MERGE_DIR}/.git" ]] || { echo "ERROR: could not move clone into ${MERGE_DIR}" >&2; exit 1; }
    fi
fi
target_sha="$(git -C "${MERGE_DIR}" rev-parse "${MERGE_COMMIT}^{commit}" 2>/dev/null || true)"
if [[ -z "${target_sha}" || "$(git -C "${MERGE_DIR}" rev-parse HEAD 2>/dev/null)" != "${target_sha}" ]]; then
    [[ -n "${target_sha}" ]] || git -C "${MERGE_DIR}" fetch -q origin "${MERGE_COMMIT}"
    git -C "${MERGE_DIR}" -c advice.detachedHead=false checkout -q "${MERGE_COMMIT}"
fi
[[ -f "${MERGE_DIR}/tools/checkpoint/merge.py" ]] || { echo "ERROR: ${MERGE_DIR} has no tools/checkpoint/merge.py" >&2; exit 1; }

mkdir -p "${SFT_OUT}/logs"
export CKPT EMA_ALPHA EMA_START EMA_END EMA_STRIDE EMA_FP32 EMA_OUT MERGE_DIR SFT_EDF
sbatch_args=(
    --parsable
    --nodes=1
    --time="${EMA_TIME:-01:00:00}"
    --account="${ACCOUNT}"
    --partition="${EMA_PARTITION:-${DEFAULT_PARTITION}}"
    --job-name="sft-ema-$(basename "${CKPT}")"
    --output="${SFT_OUT}/logs/%x-%j.out"
    --export=ALL
)
[[ -z "${AFTER:-}" ]] || sbatch_args+=(--dependency="afterok:${AFTER}")
read -r -a extra <<< "${EMA_SBATCH_EXTRA:-}"
(( ${#extra[@]} == 0 )) || sbatch_args+=("${extra[@]}")

job="$(sbatch "${sbatch_args[@]}" "${HERE}/ema.sbatch")"
dtype_label="bf16"; [[ "${EMA_FP32}" == 1 ]] && dtype_label="fp32"
echo "ema: job ${job}${AFTER:+ (after ${AFTER})}: alpha ${EMA_ALPHA} (${dtype_label}), iterations >= ${EMA_START}${EMA_END:+, <= ${EMA_END}}, every ${EMA_STRIDE}; ${CKPT} -> ${EMA_OUT}; log ${SFT_OUT}/logs/sft-ema-$(basename "${CKPT}")-${job}.out"
