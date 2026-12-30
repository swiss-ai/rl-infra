#!/bin/bash
# Submit a Megatron SFT job; invoked by run.sh for recipes with `backend: megatron-sft`.
# Run: [DRY_RUN=1|DEBUG=1|EVAL_ONLY=1] bash run.sh <task.yaml>
# Merges task and recipe YAML keys with launch-time environment overrides, freezes
# configs/manifests/validation sets under SFT_OUT/configs/<run>, runs setup/setup.sh,
# submits job/train.sbatch (supports DEBUG=1, DEBUG_SAVE=1, DRY_RUN=1, EVAL_ONLY=1),
# and optionally queues shared/sft-checkpoint/ema.sh when ema.alpha is set.
set -euo pipefail

# --- Locate the task and load site defaults ---
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
TASK="$(realpath "$1")"; shift
[[ $# -eq 0 ]] || { echo "ERROR: megatron-sft takes its settings from the environment, not the command line ($*); e.g. GBS=32 bash run.sh <task>" >&2; exit 1; }
LAUNCH_WANDB_PROJECT="${WANDB_PROJECT-}"
LAUNCH_MEGATRON_SFT_COMMIT="${MEGATRON_SFT_COMMIT-}"
BACKEND_DIR="${HERE}"
# shellcheck source=/dev/null
source "${ROOT}/sites/load.sh" && rl_infra_load

# --- Resolve the recipe and configuration helpers ---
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
key_any() {  # first non-empty value among multiple key aliases, checking task before recipe
    local f k v
    for f in "${TASK}" "${RECIPE_FILE}"; do
        for k in "$@"; do
            v="$(yq r "${f}" "${k}")"; [[ -n "${v}" && "${v}" != null ]] && { echo "${v}"; return 0; }
        done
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

# --- Merge environment overrides with task and recipe values ---
# Explicit environment values take precedence, including empty values.
# Resolve env alias VALID_DATA_ROOT before YAML lookup so it overrides task/recipe validation.root.
if [[ -z "${VALID_ROOT+x}" && -n "${VALID_DATA_ROOT+x}" ]]; then VALID_ROOT="${VALID_DATA_ROOT}"; fi
if [[ -z "${EVAL_INTERVAL+x}" ]]; then EVAL_INTERVAL="$(key_any validation.eval_interval validation.interval)"; fi
export EVAL_INTERVAL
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
LR_SCHEDULE lr.schedule
LR_WSD_DECAY_STYLE lr.wsd_decay_style
OVERRIDE_OPT_PARAM_SCHEDULER lr.override_scheduler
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
EVAL_ITERS validation.eval_iters
VALID_PCT validation.pct
EMA_ALPHA ema.alpha
EMA_START ema.start
EMA_END ema.end
EMA_STRIDE ema.stride
HANG_CATCHER hang_catcher
EOF
# Resolve (LR_WSD_DECAY_ITERS, LR_WSD_DECAY_FRACTION) as a coupled pair (env > task > recipe)
# so overriding one at a higher layer clears the other from lower layers.
if [[ -n "${LR_WSD_DECAY_ITERS:-}" && -n "${LR_WSD_DECAY_FRACTION:-}" ]]; then
    echo "ERROR: set either LR_WSD_DECAY_ITERS or LR_WSD_DECAY_FRACTION, not both" >&2; exit 1
elif [[ -n "${LR_WSD_DECAY_ITERS+x}" || -n "${LR_WSD_DECAY_FRACTION+x}" ]]; then
    LR_WSD_DECAY_ITERS="${LR_WSD_DECAY_ITERS:-}"
    LR_WSD_DECAY_FRACTION="${LR_WSD_DECAY_FRACTION:-}"
else
    LR_WSD_DECAY_ITERS=""; LR_WSD_DECAY_FRACTION=""
    for _f in "${TASK}" "${RECIPE_FILE}"; do
        _wi="$(yq r "${_f}" lr.wsd_decay_iters)"; [[ "${_wi}" != null ]] || _wi=""
        _wf="$(yq r "${_f}" lr.wsd_decay_fraction)"; [[ "${_wf}" != null ]] || _wf=""
        if [[ -n "${_wi}" && -n "${_wf}" ]]; then
            echo "ERROR: ${_f} sets both lr.wsd_decay_iters and lr.wsd_decay_fraction; set only one" >&2; exit 1
        elif [[ -n "${_wi}" || -n "${_wf}" ]]; then
            LR_WSD_DECAY_ITERS="${_wi}"; LR_WSD_DECAY_FRACTION="${_wf}"; break
        fi
    done
    unset _f _wi _wf
fi
export LR_WSD_DECAY_ITERS LR_WSD_DECAY_FRACTION
[[ -n "${SFT_DATA_ROOT}" && "${SFT_DATA_ROOT}" != "???" ]] || { echo "ERROR: the task gives no data.root (a folder of <glob>.bin/.idx)" >&2; exit 1; }
[[ "${SFT_DATA_ROOT}" == /* ]] || SFT_DATA_ROOT="${SFT_OUT}/data/${SFT_DATA_ROOT}"
export SFT_DATA_ROOT
if [[ -n "${VALID_ROOT}" ]]; then
    [[ "${VALID_ROOT}" == mix ]] && VALID_ROOT="${SFT_DATA_ROOT}/validation"
    [[ "${VALID_ROOT}" == /* ]] || VALID_ROOT="${SFT_OUT}/data/${VALID_ROOT}"
fi
export VALID_ROOT

# --- Resolve tracking settings ---
SITE_WANDB_PROJECT="${WANDB_PROJECT-}"
WANDB_PROJECT="${LAUNCH_WANDB_PROJECT:-$(key wandb_project)}"; WANDB_PROJECT="${WANDB_PROJECT:-${SITE_WANDB_PROJECT}}"
export WANDB_PROJECT WANDB_ENTITY="${WANDB_ENTITY:-apertus}" WANDB_KEY_FILE
WANDB_BASE_URL="${WANDB_BASE_URL-$(key wandb_base_url)}"
if [[ -n "${WANDB_BASE_URL}" ]]; then
    export WANDB_BASE_URL
else
    unset WANDB_BASE_URL
fi

# --- Choose run identity and site limits ---
DEBUG="${DEBUG:-0}"; DRY_RUN="${DRY_RUN:-}"; EVAL_ONLY="${EVAL_ONLY:-0}"; export EVAL_ONLY
if [[ -z "${RUN:-}" ]]; then
    if [[ "${TASK}" == "${ROOT}/experts/"* ]]; then name="${TASK#"${ROOT}"/experts/}"; else name="$(basename "${TASK}")"; fi
    name="${name%.yaml}"; RUN="${name//\//-}-$(date +%Y%m%d-%H%M%S)"
    [[ "${EVAL_ONLY}" == 1 ]] && RUN="${RUN}-EVAL"
fi
PARTITION="${PARTITION:-${DEFAULT_PARTITION}}"
if [[ "${DEBUG}" == 1 ]]; then
    [[ "${RUN}" == *-DEBUG ]] || RUN="${RUN}-DEBUG"
    PARTITION="${DEBUG_PARTITION:-debug}"; JOB_TIME="${DEBUG_JOB_TIME:-00:22:00}"
    (( NODES <= ${DEBUG_MAX_NODES:-4} )) || NODES="${DEBUG_MAX_NODES:-4}"
    if [[ -z "${EXIT_DURATION_MINS:-}" ]]; then
        job_mins="$(time_mins "${JOB_TIME}")"
        EXIT_DURATION_MINS=$(( job_mins - 7 ))
    fi
    (( EXIT_DURATION_MINS > 0 )) || { echo "ERROR: JOB_TIME (${JOB_TIME}) is too short (EXIT_DURATION_MINS=${EXIT_DURATION_MINS} <= 0)" >&2; exit 1; }
    NO_SAVE=1; [[ "${DEBUG_SAVE:-0}" == 1 ]] && NO_SAVE=0   # DEBUG_SAVE=1 keeps checkpoints, e.g. to test EMA
    export NO_SAVE EXIT_ITERS="${EXIT_ITERS:-10}" EXIT_DURATION_MINS
else
    [[ -n "${WANDB_PROJECT}" || "${EVAL_ONLY}" == 1 ]] || { echo "ERROR: a full run must log to W&B: set wandb_project in the task or WANDB_PROJECT (or DEBUG=1)" >&2; exit 1; }
    [[ -z "${WANDB_PROJECT}" || -r "${WANDB_KEY_FILE}" ]] || { echo "ERROR: W&B key file ${WANDB_KEY_FILE} not readable (set WANDB_KEY_FILE)" >&2; exit 1; }
    if [[ -z "${EXIT_DURATION_MINS:-}" ]]; then
        job_mins="$(time_mins "${JOB_TIME}")"
        EXIT_DURATION_MINS=$(( job_mins - 15 ))
    fi
    (( EXIT_DURATION_MINS > 0 )) || { echo "ERROR: JOB_TIME (${JOB_TIME}) is too short (EXIT_DURATION_MINS=${EXIT_DURATION_MINS} <= 0)" >&2; exit 1; }
    export EXIT_DURATION_MINS
fi

# --- Select the trainer checkout and freeze run inputs ---
export RUN EXP_NAME="sft/${RUN}" WORK_DIR="${SFT_OUT}" CACHE_DIR="${SFT_OUT}/cache"
export CKPT_DIR="${CKPT_DIR:-${SFT_OUT}/ckpts/${RUN}}"
# A launch-time commit override takes precedence over the recipe pin.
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

# --- Preview the launch or prepare and submit the job ---
wsd_desc=""
if [[ "${LR_SCHEDULE:-cosine}" == WSD ]]; then
    wsd_desc=" (${LR_WSD_DECAY_STYLE:-cosine}${LR_WSD_DECAY_ITERS:+, ${LR_WSD_DECAY_ITERS} iters}${LR_WSD_DECAY_FRACTION:+, frac ${LR_WSD_DECAY_FRACTION}})"
fi
echo "run ${RUN}: ${NODES} nodes, ${PARTITION}, ${JOB_TIME}; recipe $(realpath --relative-to="${ROOT}" "${RECIPE_FILE}"); data ${SFT_DATA_ROOT}/${SFT_DATA_GLOB:-tokens}"
echo "W&B ${WANDB_PROJECT:-(off)}; checkpoints ${CKPT_DIR}; LR schedule ${LR_SCHEDULE:-cosine}${wsd_desc}${VALID_ROOT:+; validation ${VALID_ROOT} every ${EVAL_INTERVAL:-500} steps}${EMA_ALPHA:+; EMA alpha ${EMA_ALPHA} after training}"
if [[ -n "${DRY_RUN}" ]]; then
    DRY_RUN=1 bash "${HERE}/job/train.sbatch"
    exit 0
fi
bash "${HERE}/setup/setup.sh"
read -r -a extra <<< "${SBATCH_EXTRA}"
job="$(sbatch --parsable --nodes="${NODES}" --time="${JOB_TIME}" --account="${ACCOUNT}" --partition="${PARTITION}" \
    --job-name="sft-${RUN}" --output="${SFT_LOG_PATTERN}" --chdir="${SFT_OUT}/logs" --export=ALL \
    ${EXCLUDE_NODES:+--exclude="${EXCLUDE_NODES}"} ${extra[@]+"${extra[@]}"} "${HERE}/job/train.sbatch")"
echo "Submitted batch job ${job} (log ${SFT_OUT}/logs/sft-${RUN}-${job}.out)"
# ema.alpha: the EMA job waits for the training job (afterok); with AUTO_REQUEUE the last link is not known here.
if [[ -n "${EMA_ALPHA}" ]]; then
    if [[ "${NO_SAVE:-0}" == 1 || "${EVAL_ONLY}" == 1 ]]; then
        echo "ema: skipped, the run saves no checkpoints"
    elif [[ "${AUTO_REQUEUE:-0}" == 1 ]]; then
        echo "ema: after the last job of the chain: CKPT=${CKPT_DIR} EMA_ALPHA=${EMA_ALPHA} EMA_START=${EMA_START:-0}${EMA_END:+ EMA_END=${EMA_END}} EMA_STRIDE=${EMA_STRIDE:-1}${EMA_FP32:+ EMA_FP32=${EMA_FP32}} bash shared/sft-checkpoint/ema.sh"
    else
        AFTER="${job}" CKPT="${CKPT_DIR}" EMA_ALPHA="${EMA_ALPHA}" EMA_START="${EMA_START}" EMA_END="${EMA_END}" EMA_STRIDE="${EMA_STRIDE}" \
            bash "${ROOT}/shared/sft-checkpoint/ema.sh"
    fi
fi
