#!/bin/bash
# Launch the 48-node 128K OpenCode Harbor run (16 trainer + 32 vLLM nodes, Single Controller async
# GRPO, SFT v0.3 iter_0017903). Like launch-128k-kcp.sh, this sets up the KCP Megatron commit and
# flash-linear-attention 0.5.2 required by linear_attention_cp_impl: kcp, but targets
# envs/harbor-verified-sft-opencode-128K-context-48n.yaml instead of the Terminus-2 task file.
#
# CAVEAT: ~/.edf/<EDF>.toml is ONE shared file that setup.sh rewrites on every launch, so the last
# setup wins. Re-run this script before relaunching at 128K if a 16K run was set up in between.
#
#   bash experiments/swe_terminal_tool_use/launch-128k-kcp-opencode-48n.sh
#
# Knobs (environment):
#   RUN            run name            (default: opencode-128k-kcp-48n-<thinking>-<timestamp>)
#   JOB_TIME       Slurm limit         (default: 24:00:00)
#   THINKING       low|medium|high     (default: the task file's own setting, high)
#   OBSERVABILITY  true|false          (default: true; passed as env.nemo_gym.observability_enabled)
#   TASK           task YAML override  (default: envs/harbor-verified-sft-opencode-128K-context-48n.yaml)
#   DRY_RUN=1      print the job without submitting
# Anything else is passed through to run.sh as a config override.
set -euo pipefail

INFRA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${INFRA}"

: "${SCRATCH:=/iopsstor/scratch/cscs/${USER}}"
: "${PROJECTS_DIR:=/capstor/store/cscs/swissai/infra01/${USER}/projects/nemo-rl-repos}"
DATA="${HARBOR_DATA_DIR:-/capstor/store/cscs/swissai/infra01/${USER}/projects/task_datasets/harbor_verified}"
TASK="${TASK:-envs/harbor-verified-sft-opencode-128K-context-48n.yaml}"
OBSERVABILITY="${OBSERVABILITY:-true}"

KCP_DIR="${KCP_MEGATRON_DIR:-${PROJECTS_DIR}/megatron-lm-moe-apertus2-kcp}"
FLA="${KCP_FLA_DIR:-${PROJECTS_DIR}/fla-0.5.2}"
L="${SCRATCH}/long-context/launch"
mkdir -p "${L}"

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

RUN="${RUN:-opencode-128k-kcp-48n-${THINKING:-high}-$(date +%Y%m%d-%H%M%S)}"
echo "== launch $(date '+%F %T') RUN=${RUN}"
echo "   task     : ${TASK}"
echo "   megatron : ${KCP_DIR} @ $(git -C "${KCP_DIR}" rev-parse --short rl-kcp) (rl-kcp)"
echo "   fla      : ${FLA}"
echo "   thinking : ${THINKING:-<task file default>}"
echo "   obs      : ${OBSERVABILITY}"
echo "   job time : ${JOB_TIME:-24:00:00}"

MEGATRON_DIR="${KCP_DIR}" \
PIN_FILE="${L}/pin-kcp-main" \
CONTAINER_SPEC="${L}/edf-kcp-main.toml.template" \
HANG_DUMP_AFTER_S="${HANG_DUMP_AFTER_S:-3600}" \
HANG_KILL_AFTER_S="${HANG_KILL_AFTER_S:-14400}" \
JOB_TIME="${JOB_TIME:-24:00:00}" \
WANDB_PROJECT="${WANDB_PROJECT:-grpo-dev}" WANDB_ENTITY="${WANDB_ENTITY:-apertus}" \
RUN="${RUN}" \
    bash run.sh "${TASK}" \
        "harbor_data_dir=${DATA}" \
        "env.nemo_gym.observability_enabled=${OBSERVABILITY}" \
        "${overrides[@]}" "$@"
