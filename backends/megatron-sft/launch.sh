#!/bin/bash
# Submit a Megatron SFT run: called by run.sh when the task's recipe says `backend: megatron-sft`.
#   bash run.sh <task.yaml>              full run (W&B required)
#   DEBUG=1 bash run.sh <task.yaml>      the site's debug partition (Clariden: at most 4 nodes, 22 minutes), 10 steps, no checkpoints
#   DRY_RUN=1 bash run.sh <task.yaml>    prints the job settings and the Megatron arguments; no setup, no job
# The task names the recipe (`recipe:`) and the data (`data.root`, a folder of rendered Apertus 2 conversations,
# <glob>.bin/.idx as sft-data-apertus2 writes them, or a relative name: a mix built by mix.sh under ${SFT_OUT}/data;
# `data.glob`, default tokens). The recipe holds the model (base
# checkpoint and its architecture flags) and the training settings; a key in the task replaces the recipe's.
# Every setting can be replaced for one launch by its variable in the environment (table at the end), e.g.
# GBS=32 LR=3e-4 bash run.sh <task>. RUN names the run; the same RUN again resumes it from its checkpoint.
# W&B: WANDB_PROJECT (launch environment, else the task's wandb_project, else site.env), WANDB_ENTITY.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
TASK="$(realpath "$1")"; shift
[[ $# -eq 0 ]] || { echo "ERROR: megatron-sft takes its settings from the environment, not the command line ($*); e.g. GBS=32 bash run.sh <task>" >&2; exit 1; }
LAUNCH_WANDB_PROJECT="${WANDB_PROJECT-}"
LAUNCH_MEGATRON_SFT_COMMIT="${MEGATRON_SFT_COMMIT-}"
BACKEND_DIR="${HERE}"
source "${ROOT}/sites/load.sh" && rl_infra_load

RECIPE_FILE="${RECIPE:-$(yq r "${TASK}" recipe)}"
[[ "${RECIPE_FILE}" == /* ]] || RECIPE_FILE="${ROOT}/${RECIPE_FILE}"
[[ -f "${RECIPE_FILE}" ]] || { echo "ERROR: recipe ${RECIPE_FILE} not found" >&2; exit 1; }
[[ "$(yq r "${RECIPE_FILE}" backend)" == megatron-sft ]] || { echo "ERROR: ${RECIPE_FILE} is not a megatron-sft recipe" >&2; exit 1; }

key() {  # first non-empty value of a key: task, then recipe
    local f v
    for f in "${TASK}" "${RECIPE_FILE}"; do
        v="$(yq r "${f}" "$1")"; [[ -n "${v}" && "${v}" != null ]] && { echo "${v}"; return 0; }
    done
    return 0
}
resolve_file() {  # absolute path as-is, else relative to task dir, else relative to ROOT
    local p="$1"
    if [[ "${p}" == /* ]]; then echo "${p}"
    elif [[ -f "$(dirname "${TASK}")/${p}" ]]; then echo "$(dirname "${TASK}")/${p}"
    else echo "${ROOT}/${p}"
    fi
}
time_mins() {  # Slurm time (MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS) -> whole minutes
    local t="$1" d=0 h=0 m=0 s=0 a="" b="" c=""
    if [[ "${t}" == *-* ]]; then
        d="${t%%-*}"; t="${t#*-}"
        IFS=: read -r h m s <<< "${t}"
        m="${m:-0}"; s="${s:-0}"
    else
        IFS=: read -r a b c <<< "${t}"
        if [[ -n "${c}" ]]; then h="${a}"; m="${b}"; s="${c}"
        elif [[ -n "${b}" ]]; then m="${a}"; s="${b}"
        else m="${a}"
        fi
    fi
    [[ "${d}" =~ ^[0-9]+$ && "${h}" =~ ^[0-9]+$ && "${m}" =~ ^[0-9]+$ && "${s}" =~ ^[0-9]+$ ]] \
        || { echo "ERROR: invalid Slurm time '${1}'" >&2; return 1; }
    echo $(( 10#${d} * 1440 + 10#${h} * 60 + 10#${m} + 10#${s} / 60 ))
}
# variable <- key (the environment at launch wins, including explicit empty overrides)
while read -r var k; do
    [[ -n "${!var+x}" ]] || printf -v "${var}" '%s' "$(key "${k}")"
    export "${var?}"
done <<'EOF'
BASE_CKPT_DIR base_checkpoint
BASE_CKPT_ITER base_iteration
NODES nodes
JOB_TIME job_time
SEQ_LEN seq_len
MBS mbs
GBS gbs
TP parallel.tp
PP parallel.pp
EP parallel.ep
CP parallel.cp
CP_IMPL parallel.cp_impl
PP_LAYOUT parallel.pp_layout
EPOCHS epochs
LR lr.lr
MLR lr.matrix
GAINS_LR lr.gains
MIN_LR lr.min
ROUTER_LR lr.router
LR_WARMUP_FRACTION lr.warmup_fraction
QB_EMA qb_ema
KDA_LEVERS kda_env
SAVE_INTERVAL save_interval
MAX_DOCS_PER_BIN max_docs_per_bin
SFT_DATA_ROOT data.root
SFT_DATA_GLOB data.glob
SFT_DATA_DEPTH data.depth
DATA_MANIFEST data.manifest
LOSS_MASK data.loss_mask
NUM_WORKERS data.num_workers
VALIDATION_MODE validation.mode
VALID_ROOT validation.root
VALID_SETS validation.sets
EVAL_INTERVAL validation.eval_interval
EVAL_ITERS validation.eval_iters
VALID_PCT validation.pct
HANG_CATCHER hang_catcher
EOF
[[ -n "${SFT_DATA_ROOT}" && "${SFT_DATA_ROOT}" != "???" ]] || { echo "ERROR: the task gives no data.root (a folder of <glob>.bin/.idx)" >&2; exit 1; }
[[ "${SFT_DATA_ROOT}" == /* ]] || SFT_DATA_ROOT="${SFT_OUT}/data/${SFT_DATA_ROOT}"   # a relative data.root is a mix under SFT_OUT/data (setup/mix.sh)
export SFT_DATA_ROOT
SITE_WANDB_PROJECT="${WANDB_PROJECT-}"
WANDB_PROJECT="${LAUNCH_WANDB_PROJECT:-$(key wandb_project)}"; WANDB_PROJECT="${WANDB_PROJECT:-${SITE_WANDB_PROJECT}}"
export WANDB_PROJECT WANDB_ENTITY="${WANDB_ENTITY:-apertus}" WANDB_KEY_FILE
WANDB_BASE_URL="${WANDB_BASE_URL-$(key wandb_base_url)}"
if [[ -n "${WANDB_BASE_URL}" ]]; then
    export WANDB_BASE_URL
else
    unset WANDB_BASE_URL
fi

DEBUG="${DEBUG:-0}"; DRY_RUN="${DRY_RUN:-}"
if [[ -z "${RUN:-}" ]]; then
    if [[ "${TASK}" == "${ROOT}/experts/"* ]]; then name="${TASK#"${ROOT}"/experts/}"; else name="$(basename "${TASK}")"; fi
    name="${name%.yaml}"; RUN="${name//\//-}-$(date +%Y%m%d-%H%M%S)"
fi
PARTITION="${PARTITION:-${DEFAULT_PARTITION}}"
if [[ "${DEBUG}" == 1 ]]; then
    [[ "${RUN}" == *-DEBUG ]] || RUN="${RUN}-DEBUG"
    PARTITION="${DEBUG_PARTITION:-debug}"; JOB_TIME="${DEBUG_JOB_TIME:-00:22:00}"
    (( NODES <= ${DEBUG_MAX_NODES:-4} )) || NODES="${DEBUG_MAX_NODES:-4}"
    # Stop training 7 minutes before the limit.
    if [[ -z "${EXIT_DURATION_MINS:-}" ]]; then
        job_mins="$(time_mins "${JOB_TIME}")"
        EXIT_DURATION_MINS=$(( job_mins - 7 ))
    fi
    (( EXIT_DURATION_MINS > 0 )) || { echo "ERROR: JOB_TIME (${JOB_TIME}) is too short (EXIT_DURATION_MINS=${EXIT_DURATION_MINS} <= 0)" >&2; exit 1; }
    export NO_SAVE=1 EXIT_ITERS="${EXIT_ITERS:-10}" EXIT_DURATION_MINS
else
    [[ -n "${WANDB_PROJECT}" ]] || { echo "ERROR: a full run must log to W&B: set wandb_project in the task or WANDB_PROJECT (or DEBUG=1)" >&2; exit 1; }
    [[ -r "${WANDB_KEY_FILE}" ]] || { echo "ERROR: W&B key file ${WANDB_KEY_FILE} not readable (set WANDB_KEY_FILE)" >&2; exit 1; }
    # Exit cleanly 15 minutes before the time limit.
    if [[ -z "${EXIT_DURATION_MINS:-}" ]]; then
        job_mins="$(time_mins "${JOB_TIME}")"
        EXIT_DURATION_MINS=$(( job_mins - 15 ))
    fi
    (( EXIT_DURATION_MINS > 0 )) || { echo "ERROR: JOB_TIME (${JOB_TIME}) is too short (EXIT_DURATION_MINS=${EXIT_DURATION_MINS} <= 0)" >&2; exit 1; }
    export EXIT_DURATION_MINS
fi

# Run layout: configs (frozen copies), logs, checkpoints and caches under SFT_OUT.
export RUN EXP_NAME="sft/${RUN}" WORK_DIR="${SFT_OUT}" CACHE_DIR="${SFT_OUT}/cache"
export CKPT_DIR="${CKPT_DIR:-${SFT_OUT}/ckpts/${RUN}}"
# A recipe may pin its own trainer commit (megatron_commit), unless overridden at launch.
RECIPE_MEGATRON_COMMIT="$(key megatron_commit || true)"
if [[ -z "${LAUNCH_MEGATRON_SFT_COMMIT}" && -n "${RECIPE_MEGATRON_COMMIT}" && "${RECIPE_MEGATRON_COMMIT}" != "${MEGATRON_SFT_COMMIT}" ]]; then
    MEGATRON_SFT_COMMIT="${RECIPE_MEGATRON_COMMIT}"
    MEGATRON_SFT_DIR="${PROJECTS_DIR}/megatron-lm-moe-ap-sft-${RECIPE_MEGATRON_COMMIT:0:9}"
fi
export MEGATRON_SFT_COMMIT MEGATRON_SFT_DIR
export MEGATRON_LM_DIR="${MEGATRON_SFT_DIR}" CONTAINER_ENV="${SFT_EDF}" TOKENIZER_MODEL FLA_VERSION FLA_GATE_URL
export SFT_EXTRA_ARGS="${SFT_EXTRA_ARGS:-}"
CONF="${SFT_OUT}/configs/${RUN}"; mkdir -p "${CONF}" "${SFT_OUT}/logs"
export CONF_DIR="${CONF}" RL_INFRA_DIR="${ROOT}" BACKEND_DIR="${HERE}"
cp "${TASK}" "${CONF}/task.yaml"; cp "${RECIPE_FILE}" "${CONF}/recipe.yaml"
if [[ -n "${DATA_MANIFEST}" ]]; then
    manifest_src="$(resolve_file "${DATA_MANIFEST}")"
    [[ -f "${manifest_src}" ]] || { echo "ERROR: data.manifest ${manifest_src} not found" >&2; exit 1; }
    cp "${manifest_src}" "${CONF}/datasets.txt"
    DATA_MANIFEST="${CONF}/datasets.txt"
    export DATA_MANIFEST
fi
if [[ -n "${VALID_SETS}" ]]; then
    valid_sets_src="$(resolve_file "${VALID_SETS}")"
    [[ -f "${valid_sets_src}" ]] || { echo "ERROR: validation.sets ${valid_sets_src} not found" >&2; exit 1; }
    cp "${valid_sets_src}" "${CONF}/validation.txt"
    VALID_SETS="${CONF}/validation.txt"
    export VALID_SETS
    if [[ -z "${VALID_DATA_PREFIXES:-}" && "${VALIDATION_MODE:-}" != off ]]; then
        VALID_DATA_NAMES="" VALID_DATA_PREFIXES=""
        while read -r vname vpath _ || [[ -n "${vname}" ]]; do
            [[ -z "${vname}" || "${vname}" == \#* ]] && continue
            [[ -n "${vpath}" && "${vpath}" != \#* ]] || { echo "ERROR: validation.sets ${VALID_SETS} line '${vname}' has no prefix" >&2; exit 1; }
            if [[ "${vpath}" != /* ]]; then
                [[ -n "${VALID_ROOT}" ]] || { echo "ERROR: validation.sets ${VALID_SETS} has relative prefix '${vpath}' but validation.root (VALID_ROOT) is not set" >&2; exit 1; }
                vpath="${VALID_ROOT%/}/${vpath}"
            fi
            VALID_DATA_NAMES+="${VALID_DATA_NAMES:+ }${vname}"
            VALID_DATA_PREFIXES+="${VALID_DATA_PREFIXES:+$'\n'}${vpath}"
        done < "${VALID_SETS}"
        export VALID_DATA_PREFIXES
        if [[ -z "${VALIDATION_MODE:-}" || "${VALIDATION_MODE}" == separate ]]; then
            export VALID_DATA_NAMES
        else
            unset VALID_DATA_NAMES
        fi
    fi
fi
yq r "${RECIPE_FILE}" 'model_args[*]' > "${CONF}/model_args.txt"
[[ -s "${CONF}/model_args.txt" ]] || { echo "ERROR: ${RECIPE_FILE} has no model_args" >&2; exit 1; }
export MODEL_ARGS_FILE="${CONF}/model_args.txt" SFT_LOG_PATTERN="${SFT_OUT}/logs/%x-%j.out"

echo "run ${RUN}: ${NODES} nodes, ${PARTITION}, ${JOB_TIME}; recipe $(realpath --relative-to="${ROOT}" "${RECIPE_FILE}"); data ${SFT_DATA_ROOT}/${SFT_DATA_GLOB:-tokens}"
echo "W&B ${WANDB_PROJECT:-(off)}; checkpoints ${CKPT_DIR}"
if [[ -n "${DRY_RUN}" ]]; then
    DRY_RUN=1 bash "${HERE}/job/train.sbatch"
    exit 0
fi
bash "${HERE}/setup/setup.sh"
read -r -a extra <<< "${SBATCH_EXTRA}"
sbatch --nodes="${NODES}" --time="${JOB_TIME}" --account="${ACCOUNT}" --partition="${PARTITION}" \
    --job-name="sft-${RUN}" --output="${SFT_LOG_PATTERN}" --chdir="${SFT_OUT}/logs" --export=ALL \
    ${EXCLUDE_NODES:+--exclude="${EXCLUDE_NODES}"} ${extra[@]+"${extra[@]}"} "${HERE}/job/train.sbatch"
