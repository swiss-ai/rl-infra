#!/bin/bash
# Submit a NeMo-RL SFT run (examples/run_sft.py): called by run.sh when the task's recipe says `backend: nemo-rl-sft`.
#   bash run.sh <task.yaml> [overrides...]           full run (W&B required)
#   DEBUG=1 bash run.sh <task.yaml> [overrides...]   debug partition, 22 minutes, 8 steps, no checkpoints
#   DRY_RUN=1 bash run.sh <task.yaml>                the frozen config and the sbatch command; no job
# The task names the recipe (`recipe:`), the training data (`sft_data:`, a JSONL file of {"messages": [...]}; the
# environment's SFT_DATA replaces it) and `wandb_project`. The recipe is a NeMo-RL SFT config plus rl-infra keys
# (backend, nodes, job_time, chat_template, lr_warmup_fraction, min_lr), which are removed from the job's copy.
# The learning-rate schedule is sized here from the data: steps = conversations // global batch x epochs, warm-up
# lr_warmup_fraction of them (at least one step), then cosine decay to min_lr. Hydra overrides after the task win;
# policy.train_global_batch_size and sft.max_num_epochs given there also size the schedule.
# Runs the NeMo-RL clone that RL launches set up (NEMO_RL_DIR); it does not run setup, which may change the clone.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
TASK="$(realpath "$1")"; shift
LAUNCH_WANDB_PROJECT="${WANDB_PROJECT-}"
source "${ROOT}/sites/load.sh" && rl_infra_load
SITE_WANDB_PROJECT="${WANDB_PROJECT-}"

RECIPE_FILE="${RECIPE:-$(yq r "${TASK}" recipe)}"
[[ "${RECIPE_FILE}" == /* ]] || RECIPE_FILE="${ROOT}/${RECIPE_FILE}"
[[ -f "${RECIPE_FILE}" ]] || { echo "ERROR: recipe ${RECIPE_FILE} not found" >&2; exit 1; }
[[ "$(yq r "${RECIPE_FILE}" backend)" == nemo-rl-sft ]] || { echo "ERROR: ${RECIPE_FILE} is not a nemo-rl-sft recipe" >&2; exit 1; }
key() {  # first non-empty value of a key: task, then recipe
    local f v
    for f in "${TASK}" "${RECIPE_FILE}"; do
        v="$(yq r "${f}" "$1")"; [[ -n "${v}" && "${v}" != null ]] && { echo "${v}"; return; }
    done
}
over() {  # value of a Hydra override on the command line, else the recipe's
    local a v=""; for a in "${ARGS[@]+"${ARGS[@]}"}"; do [[ "${a}" == "$1="* || "${a}" == "++$1="* ]] && v="${a#*=}"; done
    [[ -n "${v}" ]] && echo "${v}" || yq r "${RECIPE_FILE}" "$1"
}
ARGS=("$@")

SFT_DATA="${SFT_DATA:-$(key sft_data)}"
[[ -n "${SFT_DATA}" && "${SFT_DATA}" != "???" ]] || { echo "ERROR: no training data: set sft_data in the task or SFT_DATA" >&2; exit 1; }
[[ -f "${SFT_DATA}" ]] || { echo "ERROR: ${SFT_DATA} not found" >&2; exit 1; }
NODES="${NODES:-$(key nodes)}"
WANDB_PROJECT="${LAUNCH_WANDB_PROJECT:-$(key wandb_project)}"; WANDB_PROJECT="${WANDB_PROJECT:-${SITE_WANDB_PROJECT}}"
export WANDB_PROJECT WANDB_ENTITY="${WANDB_ENTITY:-apertus}"
DEBUG="${DEBUG:-0}"; DRY_RUN="${DRY_RUN:-0}"
if [[ -z "${RUN:-}" ]]; then
    if [[ "${TASK}" == "${ROOT}/experts/"* ]]; then name="${TASK#"${ROOT}"/experts/}"; else name="$(basename "${TASK}")"; fi
    name="${name%.yaml}"; RUN="${name//\//-}-$(date +%Y%m%d-%H%M%S)"
fi
OVR=()
if [[ "${DEBUG}" == 1 ]]; then
    [[ "${RUN}" == *-DEBUG ]] || RUN="${RUN}-DEBUG"
    PARTITION=debug; JOB_TIME=00:22:00
    OVR+=(sft.max_num_steps=8 checkpointing.enabled=false)
else
    [[ -n "${WANDB_PROJECT}" ]] || { echo "ERROR: a full run must log to W&B: set wandb_project in the task or WANDB_PROJECT (or DEBUG=1)" >&2; exit 1; }
    [[ -r "${WANDB_KEY_FILE:-}" ]] || { echo "ERROR: W&B key file '${WANDB_KEY_FILE:-}' not readable (set WANDB_KEY_FILE)" >&2; exit 1; }
    JOB_TIME="${JOB_TIME:-$(key job_time)}"
fi
export RUN ACCOUNT PARTITION="${PARTITION:-${DEFAULT_PARTITION}}" JOB_TIME SCRIPT=examples/run_sft.py PREFLIGHT=0

# --- frozen copies: the recipe without the rl-infra keys, the chat template, a small validation file
DIR="${OUT}/configs/${RUN}-$(date +%Y%m%d-%H%M%S)"; mkdir -p "${DIR}"
CFG="${DIR}/sft.yaml"
cp "${RECIPE_FILE}" "${CFG}"
for k in backend nodes job_time chat_template lr_warmup_fraction min_lr; do yq d -i "${CFG}" "${k}"; done
TEMPLATE="$(key chat_template)"; [[ "${TEMPLATE}" == /* ]] || TEMPLATE="${ROOT}/${TEMPLATE}"
cp "${TEMPLATE}" "${DIR}/chat_template.jinja"
head -n 64 "${SFT_DATA}" > "${DIR}/val.jsonl"
cp "${TASK}" "${DIR}/task.yaml"

# --- learning-rate schedule from the data (NeMo-RL's SFT loader drops the last partial batch)
ROWS="$(wc -l < "${SFT_DATA}")"; GBS="$(over policy.train_global_batch_size)"; EPOCHS="$(over sft.max_num_epochs)"
STEPS=$(( ROWS / GBS * EPOCHS ))
(( STEPS > 1 )) || { echo "ERROR: ${ROWS} conversations at global batch ${GBS} give ${STEPS} steps" >&2; exit 1; }
FRAC="$(key lr_warmup_fraction)"; MIN_LR="$(key min_lr)"
WARMUP="$(awk -v s="${STEPS}" -v f="${FRAC}" 'BEGIN { w = int(s * f + 0.999999); print (w < 1 ? 1 : w) }')"
yq w -i "${CFG}" 'policy.scheduler[0].kwargs.start_factor' "$(awk -v w="${WARMUP}" 'BEGIN { printf "%.6g", 1 / w }')"
yq w -i "${CFG}" 'policy.scheduler[0].kwargs.total_iters' "${WARMUP}"
yq w -i "${CFG}" 'policy.scheduler[1].kwargs.T_max' "$(( STEPS - WARMUP ))"
yq w -i "${CFG}" 'policy.scheduler[1].kwargs.eta_min' "${MIN_LR}"
yq w -i "${CFG}" 'policy.scheduler[2].milestones[0]' "${WARMUP}"
OVR=(data.train.data_path="${SFT_DATA}" data.validation.data_path="${DIR}/val.jsonl"
     policy.tokenizer.chat_template="${DIR}/chat_template.jinja" "${OVR[@]}")

echo "Task:    ${TASK}"
echo "Recipe:  ${RECIPE_FILE}"
echo "Data:    ${SFT_DATA} (${ROWS} conversations): ${STEPS} steps of ${GBS} x ${EPOCHS} epoch(s), warm-up ${WARMUP}, cosine to ${MIN_LR}"
echo "Run:     ${RUN} ($([[ "${DEBUG}" == 1 ]] && echo debug || echo full) run, ${NODES} nodes, ${PARTITION}, ${JOB_TIME}); W&B ${WANDB_PROJECT:-(off)}"
echo "Config:  ${CFG}"
[[ -e "${NEMO_RL_DIR}/.git" ]] || { echo "ERROR: no NeMo-RL clone at ${NEMO_RL_DIR}: run backends/nemo-rl/setup/setup.sh (or an RL launch) once" >&2; exit 1; }
exec bash "${ROOT}/backends/nemo-rl/launch.sh" "${CFG}" "${NODES}" "${RUN}" "${OVR[@]}" "${ARGS[@]+"${ARGS[@]}"}"
