#!/bin/bash
# Train Apertus 2 Chonk with GRPO from a single task file (on any cluster with a sites/ profile):
#   bash run.sh <task.yaml> [overrides...]        e.g.  bash run.sh envs/gsm8k.yaml
# The task file describes the RL environment: dataset, prompt and reward. Everything else
# comes from a recipe in recipes/: the one the task names in `defaults:`, otherwise vLLM + AdamW
# on 8 trainer and 4 inference nodes, run as a 5-hour job (preemptable on Alps) that saves the
# final weights. Every run first brings the setup up to date; the first one clones the sources
# and stages the 200 GB model, later ones take seconds. RECIPE, RUN, PARTITION, JOB_TIME and
# ACCOUNT override the defaults; DRY_RUN=1 shows the job without submitting it. A task that names
# a `script` runs it instead of the default entry point; Gym tasks do, and get Gym set up too.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
[[ $# -ge 1 && -f "$1" ]] || { sed -n '2,9s/^# \{0,1\}//p' "$0"; exit 1; }
TASK="$(realpath "$1")"; shift
if [[ "$(basename "${TASK}")" == ifgym.yaml ]]; then
    export IFGYM_ROOT="${IFGYM_ROOT:-$(cd "${ROOT}/.." && pwd)}"
fi
TASK_RECIPE="$(yq r "${TASK}" defaults)"
[[ -z "${TASK_RECIPE}" ]] || TASK_RECIPE="$(dirname "${TASK}")/${TASK_RECIPE}"
RECIPE="$(realpath "${RECIPE:-${TASK_RECIPE:-${ROOT}/recipes/apertus2-chonk-vllm-adamw.yaml}}")"
NODES="$(yq r "${RECIPE}" cluster.num_nodes)"
RUN="${RUN:-$(basename "${TASK}" .yaml)-$(date +%Y%m%d-%H%M%S)}"
APERTUS2_DIR="${ROOT}/backends/nemo-rl/apertus2"
source "${ROOT}/sites/load.sh" && rl_infra_load "${APERTUS2_DIR}/env"
if [[ "$(basename "${TASK}")" == ifgym.yaml ]]; then
    export IFGYM_PREPARED_CHECKOUT=1
    export PROJECTS_DIR="${IFGYM_PROJECTS_DIR:-${SCRATCH}/ifgym-nemo-rl}"
    export NEMO_RL_DIR="${IFGYM_NEMO_RL_DIR:-${PROJECTS_DIR}/nemo-rl}"
    export IMAGE_WORK="${IFGYM_IMAGE_WORK:-${APERTUS2_IMAGE_MASTER}}"
    export EDF_NAME="${IFGYM_EDF_NAME:-nemo-rl-ifgym}"
    export PARTITION="${PARTITION:-debug}" JOB_TIME="${JOB_TIME:-00:45:00}"
fi
export ACCOUNT PARTITION="${PARTITION:-${RUN_PARTITION:-${DEFAULT_PARTITION}}}" JOB_TIME="${JOB_TIME:-05:00:00}" SCRATCH
# HOME inside the container is not yours; task files find your files under ${oc.env:RL_USER_HOME}.
export RL_USER_HOME="${HOME}"
mkdir -p "${OUT}/configs"
# pydeps.sh replaces an overlay when its list changes, and running jobs import from it, so a task
# with a script gets an overlay of its own.
TASK_SCRIPT="$(yq r "${TASK}" script)"
if [[ -n "${TASK_SCRIPT}" ]]; then
    export SCRIPT="${TASK_SCRIPT}" PYDEPS_GYM=1 PYDEPS="${IFGYM_PYDEPS:-${SCRATCH}/nemo-rl-apertus2/pydeps-gym}"
    # Gym builds its server venvs with uv and keeps uv's cache (about 70k files per build) in the
    # directory NeMo-RL gives it: the container's `uv cache dir`, unless the config names one. NeMo-RL's
    # ray.sub unsets UV_CACHE_DIR before srun, so under pyxis (HANGANG) the container spec's value never
    # arrives and the cache fell back to $XDG_CACHE_HOME/uv on scratch, whatever JOB_UV_CACHE_DIR said.
    # Naming it in the config works on every site; it goes first, so a command-line override still wins.
    set -- "++env.nemo_gym.uv_cache_dir=${JOB_UV_CACHE_DIR:-${SCRATCH}/.cache/uv}" "$@"
fi
# Native Apertus 2 conversations need apertus-common even when the model is already staged.
# Keep their overlay separate from jobs that use the plain Gym runtime.
SFT_EXPORT="$(yq r "${RECIPE}" sft_export)"
OUTPUT_FORMAT="$(yq r "${RECIPE}" policy.generation.output_format)"
if [[ -n "${SFT_EXPORT}" || "${OUTPUT_FORMAT}" == apertus2 ]]; then
    source "${PIN_FILE}"
    export PYDEPS_APERTUS2="${SCRATCH}/nemo-rl-apertus2/apertus-common-${APERTUS_COMMON_COMMIT:0:9}"
    export PYDEPS="${PYDEPS}-apertus2"
fi
if [[ -n "${SFT_EXPORT}" ]]; then
    # Relative to SCRATCH, or absolute for an export that stays where it is (e.g. in the store).
    [[ "${SFT_EXPORT}" == /* ]] && SRC="${SFT_EXPORT}" || SRC="${SCRATCH}/${SFT_EXPORT}"
    export SRC DST="${SCRATCH}/models/$(basename "${SFT_EXPORT}")"
    # An export that already carries the modeling code (MODELING_SOURCE) is linked whole and only read;
    # stage_model.sh checks its hfconverter commit and auto_map.
    if [[ -f "${SRC}/MODELING_SOURCE" ]]; then
        export CHONK_MODEL_STAGE=link
    else
        export CHONK_MODEL_STAGE=copy STAGE_SHARDS=link
    fi
fi

LOG="${OUT}/setup-${RUN}.log"
echo "== setup (log: ${LOG})"
if [[ "${SITE}" == hangang && "${IFGYM_RUNTIME_READY:-0}" == 1 ]]; then
    # Read-only verification replaces repeated source setup/staging on login.
    # Missing/stale components fail closed; the launcher prepares fresh trees
    # in a CPU allocation and never modifies an active shared runtime here.
    "${IFGYM_RUNTIME_PYTHON:?runtime verifier interpreter missing}" \
        "${ROOT}/experiments/ifgym/kisti_runtime.py" verify \
        --checkout "$NEMO_RL_DIR" --projects "$PROJECTS_DIR" --scratch "$SCRATCH" \
        --repo "${IFGYM_ROOT}" > "$LOG" 2>&1 || {
            cat "$LOG"; echo "ERROR: runtime validation failed; no training submitted" >&2; exit 1;
        }
else
{ SKIP_VLLM_IMAGE=1 bash "${APERTUS2_DIR}/setup.sh" \
    && { [[ "$(basename "${TASK}")" == ifgym.yaml ]] || bash "${ROOT}/experiments/grpo-chonk/stage_model.sh"; } \
    && { [[ -z "${TASK_SCRIPT}" ]] || bash "${APERTUS2_DIR}/setup-gym.sh"; }; } \
    > "${LOG}" 2>&1 || { tail -n 20 "${LOG}"; echo "ERROR: setup failed, see ${LOG}" >&2; exit 1; }
fi

# The task is merged over the recipe, so it can also override any recipe setting. Its copy drops
# its own defaults, which would otherwise merge the recipe that RECIPE replaced over this one, and
# its script, which is not a config key.
CFG="${OUT}/configs/${RUN}.yaml"
yq d "${TASK}" defaults | yq d - script > "${OUT}/configs/${RUN}-task.yaml"
printf 'defaults:\n  - %s\n  - %s\n' "${RECIPE}" "${OUT}/configs/${RUN}-task.yaml" > "${CFG}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exec bash "${APERTUS2_DIR}/launch.sh" "${CFG}" "${NODES}" "${RUN}" "$@"
fi
submitted="$(bash "${APERTUS2_DIR}/launch.sh" "${CFG}" "${NODES}" "${RUN}" "$@" | tee /dev/stderr | grep -oE 'Submitted batch job [0-9]+')"
jobid="${submitted##* }"
if [[ -n "${JOB_ID_FILE:-}" ]]; then
    printf '%s\n' "${jobid}" > "${JOB_ID_FILE}"
fi
echo
echo "Run ${RUN} is job ${jobid}."
echo "  training log:   ${OUT}/slurm/${jobid}-logs/ray-driver.log"
echo "  metrics:        ${OUT}/logs/${RUN}"
echo "  final weights:  ${OUT}/results/${RUN}"
