#!/bin/bash
# Launch the 128K Harbor run. The 128K task file needs context parallelism for the KDA layers
# (policy.megatron_cfg.model_overrides.linear_attention_cp_impl: kcp), and that field only exists
# on the KCP build of Megatron-Bridge. Plain `bash run.sh envs/harbor-verified-sft-128K-context.yaml`
# therefore CANNOT launch this config: it loads the stock provider and dies in _merge_model_overrides
# with "linear_attention_cp_impl does not match a configurable field on ... Apertus2ModelProvider"
# about 7 minutes in (job 4093037, 2026-12-02). Use this script instead.
#
# CAVEAT: ~/.edf/<EDF>.toml is ONE shared file that setup.sh rewrites on every launch, so the last
# setup wins. Launching a 16K run replaces the KCP PYTHONPATH (megatron-lm-moe-apertus2-kcp plus
# fla-0.5.2) with the stock one, and vice versa. Two differently shaped runs cannot be prepared at
# the same time; a job already started keeps the EDF it launched with, so only the NEXT job is hit.
# If a 16K run was set up after this script ran, run this script again before relaunching at 128K.
#
#   bash experiments/swe_terminal_tool_use/launch-128k-kcp.sh
#
# Knobs (environment):
#   RUN        run name            (default: 128k-kcp-<thinking>-<timestamp>)
#   JOB_TIME   Slurm limit         (default: 02:00:00)
#   THINKING   low|medium|high     (default: the task file's own setting, no override)
#   DRY_RUN=1  print the job without submitting
# Anything else is passed through to run.sh as a config override.
set -euo pipefail

INFRA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${INFRA}"

# SCRATCH and PROJECTS_DIR come from sites/load.sh + site.env; resolve them the same way run.sh will.
: "${SCRATCH:=/iopsstor/scratch/cscs/${USER}}"
: "${PROJECTS_DIR:=/capstor/store/cscs/swissai/infra01/${USER}/projects/nemo-rl-repos}"
DATA="${HARBOR_DATA_DIR:-/capstor/store/cscs/swissai/infra01/${USER}/projects/task_datasets/harbor_verified}"

KCP_DIR="${KCP_MEGATRON_DIR:-${PROJECTS_DIR}/megatron-lm-moe-apertus2-kcp}"
FLA="${KCP_FLA_DIR:-${PROJECTS_DIR}/fla-0.5.2}"
L="${SCRATCH}/long-context/launch"
mkdir -p "${L}"

# KCP needs its own Megatron commit and flash-linear-attention 0.5.2 ahead of the image's copy.
[[ -d "${FLA}/fla/ops/cp" ]] || { echo "ERROR: ${FLA} has no flash-linear-attention 0.5.2 (fla/ops/cp); set KCP_FLA_DIR" >&2; exit 1; }
git -C "${KCP_DIR}" rev-parse rl-kcp >/dev/null 2>&1 || { echo "ERROR: no rl-kcp branch in ${KCP_DIR}; set KCP_MEGATRON_DIR" >&2; exit 1; }

sed "s/^MEGATRON_COMMIT=.*/MEGATRON_COMMIT=$(git -C "${KCP_DIR}" rev-parse rl-kcp)/" \
    backends/nemo-rl/apertus2/pin > "${L}/pin-kcp-main"
sed "s|:@@MEGATRON_DIR@@:|:@@MEGATRON_DIR@@:${FLA}:|" \
    backends/nemo-rl/apertus2/edf.toml.template > "${L}/edf-kcp-main.toml.template"
grep -q "fla-0.5.2" "${L}/edf-kcp-main.toml.template" \
    || { echo "ERROR: could not add fla-0.5.2 to PYTHONPATH" >&2; exit 1; }
grep -q "VLLM_NO_USAGE_STATS" "${L}/edf-kcp-main.toml.template" \
    || echo "WARN: the vLLM usage-stats fix is missing from the EDF template (it keeps writes out of \$HOME)"

# Optional thinking frame. The SFT data for v0.2/v0.3 covered low/medium/high; v0.1 was medium only.
overrides=()
if [[ -n "${THINKING:-}" ]]; then
    case "${THINKING}" in
        high)   frame="${INFRA}/envs/apertus2-system-high.json" ;;
        medium) frame="${INFRA}/envs/apertus2-system.json" ;;
        low)    frame="${INFRA}/envs/apertus2-system-low.json" ;;
        *)      echo "ERROR: THINKING must be low, medium or high" >&2; exit 1 ;;
    esac
    [[ -f "${frame}" ]] || { echo "ERROR: no frame file ${frame}" >&2; exit 1; }
    overrides+=("policy.generation.system_prompt_file=${frame}")
fi

RUN="${RUN:-128k-kcp-${THINKING:-default}-$(date +%Y%m%d-%H%M%S)}"
echo "== launch $(date '+%F %T') RUN=${RUN}"
echo "   megatron : ${KCP_DIR} @ $(git -C "${KCP_DIR}" rev-parse --short rl-kcp) (rl-kcp)"
echo "   fla      : ${FLA}"
echo "   thinking : ${THINKING:-<task file default>}"
echo "   job time : ${JOB_TIME:-02:00:00}"

MEGATRON_DIR="${KCP_DIR}" \
PIN_FILE="${L}/pin-kcp-main" \
CONTAINER_SPEC="${L}/edf-kcp-main.toml.template" \
HANG_DUMP_AFTER_S="${HANG_DUMP_AFTER_S:-3600}" \
HANG_KILL_AFTER_S="${HANG_KILL_AFTER_S:-14400}" \
JOB_TIME="${JOB_TIME:-02:00:00}" \
WANDB_PROJECT="${WANDB_PROJECT:-grpo-dev}" WANDB_ENTITY="${WANDB_ENTITY:-apertus}" \
RUN="${RUN}" \
    bash run.sh envs/harbor-verified-sft-128K-context.yaml \
        "harbor_data_dir=${DATA}" "${overrides[@]}" "$@"
