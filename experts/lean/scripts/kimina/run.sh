#!/bin/bash
# A Lean task with the Kimina Lean Server inside the training job: the repository's run.sh with the server started on
# the job's first node (in_job.sbatch) and its address and key read by the training at job start (endpoint.sh).
#   bash experts/lean/scripts/kimina/run.sh [<task.yaml>] [overrides...]   (default experts/lean/dev/kimina-goedel.yaml)
#   DRY_RUN=1, DEBUG=1, RUN, SIZE, JOB_TIME, PARTITION as for run.sh.
# Settings: KIMINA_REPLS (REPLs of the server and requests in flight, default 16; about 2.2 GB each at peak, on the
# first node, which is also a trainer node and the Ray head), KIMINA_HEAD_LIMIT, KIMINA_PORT, KIMINA_RESTARTS,
# KIMINA_MEMBIND, KIMINA_NICE (in_job.sbatch), HEADER_ROWS (rows whose Lean header the REPLs import at start-up, default
# the training rows).
set -euo pipefail
KIMINA_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${KIMINA_DIR}/../../../.." && pwd)"
TASK="${ROOT}/experts/lean/dev/kimina-goedel.yaml"
if [[ $# -ge 1 && "$1" == *.yaml ]]; then TASK="$(realpath "$1")"; shift; fi
# sbatch passes the whole environment into the job, and ray.sub prints most of it: keep secrets out. W&B reads its key
# from WANDB_KEY_FILE (site.env).
unset WANDB_API_KEY HF_TOKEN OPENAI_API_KEY
source "${ROOT}/sites/load.sh" && rl_infra_load
source "${KIMINA_DIR}/env"
source "${KIMINA_DIR}/pin"
source "${KIMINA_DIR}/kimina.sh"
[[ -x "$(kimina_repl_bin)" ]] || { echo "ERROR: no Kimina install in ${KIMINA_INSTALL}; run ${KIMINA_DIR}/setup.sh first" >&2; exit 1; }
rows="${HEADER_ROWS:-${RL_DATA_DIR}/lean-kimina/goedel-clean.v434.jsonl}"
[[ -s "${rows}" ]] || { echo "ERROR: no training rows ${rows} (see ${KIMINA_DIR}/README.md)" >&2; exit 1; }

# The run's name decides where the server writes its address, so it is fixed here (run.sh keeps a RUN it is given).
name="${TASK#"${ROOT}"/experts/}"; name="${name%.yaml}"
RUN="${RUN:-${name//\//-}-$(date +%Y%m%d-%H%M%S)}"
[[ "${DEBUG:-0}" == 1 && "${RUN}" != *-DEBUG ]] && RUN="${RUN}-DEBUG"
export RUN
REPLS="${KIMINA_REPLS:-16}"
ENDPOINT="${SCRATCH}/lean-kimina/runs/${RUN}/endpoint"

K=env.nemo_gym.math_formal_lean.resources_servers.math_formal_lean
# Single quotes: the $(...) reach the driver command unexpanded and run in the job, once the server is up.
args=(
    "${K}.kimina_url="'$(KIMINA_ENDPOINT_FILE='"${ENDPOINT}"' bash '"${KIMINA_DIR}"'/endpoint.sh url)'
    "${K}.kimina_api_key="'$(KIMINA_ENDPOINT_FILE='"${ENDPOINT}"' bash '"${KIMINA_DIR}"'/endpoint.sh key)'
    "${K}.kimina_max_inflight=${REPLS}"
)
# in_job.sbatch's settings reach the job through sbatch's environment, under KIMINA_ names (ray.sub reads PORT as Ray's
# own port).
export BATCH_SCRIPT="${KIMINA_DIR}/in_job.sbatch" KIMINA_DIR KIMINA_RL_INFRA="${ROOT}" KIMINA_ENDPOINT_FILE="${ENDPOINT}" \
    KIMINA_HEADER_ROWS="${rows}" KIMINA_REPLS="${REPLS}" KIMINA_HEAD_LIMIT="${KIMINA_HEAD_LIMIT:-600}"
echo "Kimina:  ${REPLS} REPLs inside the job; endpoint ${ENDPOINT}"
exec bash "${ROOT}/run.sh" "${TASK}" "${args[@]}" "$@"
