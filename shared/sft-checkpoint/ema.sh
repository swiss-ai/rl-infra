#!/bin/bash
# EMA of a Megatron SFT/NTP run's checkpoints, the stand-in for the LR decay of a constant-LR run (lr.schedule:
# constant). Recipe of swiss-ai/apertus-program#1395 (Andres Nowak, MegaChonk): plain fp32 bias-corrected EMA,
# alpha 0.1 at a stride of 100 steps, no sphere reprojection (reprojection was worse), router state averaged
# (no measurable effect); about 7 % lower uncheatable BPB than the unmerged checkpoint in the middle of the decay.
# Merged with Megatron-LM-MoE tools/checkpoint/merge.py (swiss-ai/Megatron-LM-MoE#49, MERGE_COMMIT), cloned once.
# backends/megatron-sft/launch.sh calls this after submitting a run whose task sets ema.alpha; by hand:
#   CKPT=<run's checkpoint folder> [EMA_ALPHA=0.1] [EMA_START=<first iteration>] [EMA_STRIDE=<every n-th checkpoint>] \
#       [EMA_OUT=<folder>] [AFTER=<job id>] bash shared/sft-checkpoint/ema.sh
# Output: EMA_OUT (default <CKPT>-ema<alpha>), a checkpoint root with its tracker file at the last merged iteration,
# fp32, without optimizer state: export it for RL (export_kda.sh). Continued training goes on from CKPT, the raw
# checkpoints with their optimizer state, not from the EMA.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
BACKEND_DIR="${ROOT}/backends/megatron-sft"
source "${ROOT}/sites/load.sh" && rl_infra_load
: "${CKPT:?CKPT=<checkpoint folder of the run>}"
CKPT="${CKPT%/}"
EMA_ALPHA="${EMA_ALPHA:-0.1}"
EMA_START="${EMA_START:-0}"
EMA_STRIDE="${EMA_STRIDE:-1}"
EMA_OUT="${EMA_OUT:-${CKPT}-ema${EMA_ALPHA}}"
MERGE_COMMIT="${MERGE_COMMIT:-b589136774e4aca989dc059976e3a3a7c4287485}"
MERGE_DIR="${MERGE_DIR:-${PROJECTS_DIR}/megatron-lm-moe-merge-${MERGE_COMMIT:0:9}}"
[[ -d "${MERGE_DIR}/.git" ]] || git clone -q --filter=blob:none --no-checkout "${MEGATRON_SFT_URL}" "${MERGE_DIR}"
if [[ "$(git -C "${MERGE_DIR}" rev-parse HEAD 2>/dev/null)" != "${MERGE_COMMIT}" ]]; then
    git -C "${MERGE_DIR}" cat-file -e "${MERGE_COMMIT}^{commit}" 2>/dev/null || git -C "${MERGE_DIR}" fetch -q origin "${MERGE_COMMIT}"
    git -C "${MERGE_DIR}" -c advice.detachedHead=false checkout -q "${MERGE_COMMIT}"
fi
[[ -f "${MERGE_DIR}/tools/checkpoint/merge.py" ]] || { echo "ERROR: ${MERGE_DIR} has no tools/checkpoint/merge.py" >&2; exit 1; }
mkdir -p "${SFT_OUT}/logs"
read -r -a extra <<< "${EMA_SBATCH_EXTRA:-}"
job="$(sbatch --parsable ${AFTER:+--dependency=afterok:${AFTER}} --nodes=1 --time="${EMA_TIME:-01:00:00}" \
    --account="${ACCOUNT}" --partition="${EMA_PARTITION:-${DEFAULT_PARTITION}}" \
    --job-name="sft-ema-$(basename "${CKPT}")" --output="${SFT_OUT}/logs/%x-%j.out" \
    --export=ALL,CKPT="${CKPT}",EMA_ALPHA="${EMA_ALPHA}",EMA_START="${EMA_START}",EMA_STRIDE="${EMA_STRIDE}",EMA_OUT="${EMA_OUT}",MERGE_DIR="${MERGE_DIR}",SFT_EDF="${SFT_EDF}" \
    ${extra[@]+"${extra[@]}"} "${HERE}/ema.sbatch")"
echo "ema: job ${job}${AFTER:+ (after ${AFTER})}: alpha ${EMA_ALPHA}, iterations >= ${EMA_START}, every ${EMA_STRIDE}; ${CKPT} -> ${EMA_OUT}; log ${SFT_OUT}/logs/sft-ema-$(basename "${CKPT}")-${job}.out"
