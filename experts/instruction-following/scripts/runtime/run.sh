#!/usr/bin/env bash
set -euo pipefail

IFGYM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_INFRA_DIR="$(cd "${IFGYM_DIR}/../../../.." && pwd)"
IFGYM_BACKEND_DIR="${RL_INFRA_DIR}/experts/instruction-following/scripts/setup"
export EXPERT_DIR="${RL_INFRA_DIR}/experts/instruction-following"
WORKSPACE_ROOT="$(cd "${RL_INFRA_DIR}/.." && pwd)"
if [[ "${SITE:-cscs}" == hangang ]]; then
    SCRATCH="${SCRATCH:-/scratch/${USER}}"
else
    SCRATCH="${SCRATCH:-/iopsstor/scratch/cscs/${USER}}"
fi
if [[ -n "${OUT:-}" ]]; then
    OUT_RESOLVED="$(realpath -m -- "${OUT}")"
    case "${OUT_RESOLVED}" in
        /capstor/store|/capstor/store/*)
            echo "IFGym training output cannot be written to read-only Store: ${OUT_RESOLVED}" >&2
            exit 1
            ;;
    esac
fi
TRAIN_FILE="${IFGYM_TRAIN_FILE:-${SCRATCH}/ifgym-data/v3-multiturn-if-2k/train.jsonl}"
VALIDATION_FILE="${IFGYM_VALIDATION_FILE:-${SCRATCH}/ifgym-data/v3-multiturn-if-2k/validation.jsonl}"
REQUESTED_MODEL=""
MODEL_RECIPE="${RECIPE:-}"
if [[ -n "${MODEL_RECIPE}" ]]; then
    # workflow.py selects the config; use its exact path instead of maintaining
    # a second model-to-config table in this launcher.
    if [[ -z "${REQUESTED_MODEL}" && $# -gt 0 && "$1" != *=* && "$1" != *.yaml && "$1" != *.yml && "$1" != */* ]]; then
        REQUESTED_MODEL="$1"
        shift
    elif [[ -n "${MODEL_NAME:-}" ]]; then
        REQUESTED_MODEL="${MODEL_NAME}"
        if [[ $# -gt 0 && "$1" == "${REQUESTED_MODEL}" ]]; then
            shift
        fi
    elif [[ $# -gt 0 && "$1" == "${MODEL_RECIPE}" ]]; then
        shift
    fi
else
    # Direct calls provide the config path/name first, then optional overrides.
    MODEL_RECIPE="${1:-}"
    [[ -n "${MODEL_RECIPE}" ]] || {
        echo "Pass a config path as the first argument or set RECIPE to the selected config." >&2
        exit 2
    }
    shift
fi
if [[ ! -f "${MODEL_RECIPE}" && -f "${IFGYM_DIR}/${MODEL_RECIPE}" ]]; then
    MODEL_RECIPE="${IFGYM_DIR}/${MODEL_RECIPE}"
fi
[[ -f "${MODEL_RECIPE}" ]] || { echo "Missing IFGym experiment: ${MODEL_RECIPE}" >&2; exit 1; }
MODEL_RECIPE="$(realpath -- "${MODEL_RECIPE}")"
if [[ -z "${REQUESTED_MODEL}" ]]; then
    CONFIG_NAME="$(basename -- "${MODEL_RECIPE}")"
    REQUESTED_MODEL="${CONFIG_NAME%%-ifgym-*}"
    REQUESTED_MODEL="${REQUESTED_MODEL%.yaml}"
    REQUESTED_MODEL="${REQUESTED_MODEL%.yml}"
fi
MODEL_FAMILY="${IFGYM_MODEL_FAMILY:-}"
if [[ -z "${MODEL_FAMILY}" ]]; then
    case "${REQUESTED_MODEL}" in
        chonk*) MODEL_FAMILY=chonk ;;
        apertus*) MODEL_FAMILY=apertus8b ;;
        *) echo "Cannot infer model family from '${REQUESTED_MODEL}'; set IFGYM_MODEL_FAMILY." >&2; exit 2 ;;
    esac
fi
MODEL="${MODEL_FAMILY}"
TASK_DIR="$(mktemp -d)"
trap 'rm -rf "${TASK_DIR}"' EXIT
source "${RL_INFRA_DIR}/backends/nemo-rl/config/config.sh"
config_resolve "${MODEL_RECIPE}" "${TASK_DIR}/resolved-task.yaml"
IFGYM_MAX_TOTAL_SEQUENCE_LENGTH="$(yq r "${TASK_DIR}/resolved-task.yaml" context)"
if [[ ! "${IFGYM_MAX_TOTAL_SEQUENCE_LENGTH}" =~ ^[0-9]+$ ]] || (( 10#${IFGYM_MAX_TOTAL_SEQUENCE_LENGTH} <= 0 )); then
    echo "Invalid or missing policy.max_total_sequence_length in ${MODEL_RECIPE}: '${IFGYM_MAX_TOTAL_SEQUENCE_LENGTH}'" >&2
    exit 1
fi
export IFGYM_MAX_TOTAL_SEQUENCE_LENGTH

case "${IFGYM_DEFER_DATASET_CACHE_VALIDATION:-0}" in
    0) [[ -s "${TRAIN_FILE}" && -s "${VALIDATION_FILE}" ]] || {
           echo "Missing IFGym dataset: ${TRAIN_FILE} or ${VALIDATION_FILE}" >&2
           exit 1
       } ;;
    1)
        [[ "${SITE:-}" == hangang ]] || {
            echo "ERROR: deferred dataset validation is HANGANG-only." >&2; exit 1;
        }
        [[ -n "${IFGYM_PLAN_FILE:-}" && -f "${IFGYM_PLAN_FILE}" ]] || {
            echo "ERROR: deferred dataset validation requires a persisted IFGym plan." >&2; exit 1;
        }
        [[ -x "${IFGYM_PLAN_PYTHON:-}" ]] || {
            echo "ERROR: deferred dataset validation requires the planner Python interpreter." >&2; exit 1;
        }
        "${IFGYM_PLAN_PYTHON}" - "${IFGYM_PLAN_FILE}" "${TRAIN_FILE}" "${VALIDATION_FILE}" <<'PY'
import json
from pathlib import Path
import sys

plan_path, train_path, validation_path = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text(encoding="utf-8"))
if plan.get("site") != "hangang" or plan.get("shared_dataset_cache") is not True:
    raise SystemExit("ERROR: cache validation deferral does not match a HANGANG shared-cache plan")
spec = plan.get("dataset_cache") or {}
artifacts = spec.get("artifacts") or {}
if not spec.get("version_id") or not spec.get("root"):
    raise SystemExit("ERROR: shared-cache plan has no immutable dataset cache version")
scratch = Path((plan.get("runtime_bindings") or {}).get("scratch", ""))
cache_root = Path(spec["root"]).resolve()
if not scratch.is_absolute() or scratch.resolve() not in cache_root.parents:
    raise SystemExit("ERROR: shared dataset cache root is outside this plan's scratch directory")
expected_pairs = {(Path(phase["train"]), Path(phase["validation"]))
                  for phase in plan.get("phases", [])}
execution = plan.get("execution_phase")
if execution:
    expected_pairs.add((Path(execution["train"]), Path(execution["validation"])))
pair = (train_path.resolve(), validation_path.resolve())
if pair not in {(left.resolve(), right.resolve()) for left, right in expected_pairs}:
    raise SystemExit("ERROR: requested cache artifacts do not match the persisted phase paths")
if str(train_path.resolve()) not in artifacts.values() or str(validation_path.resolve()) not in artifacts.values():
    raise SystemExit("ERROR: requested data paths are not artifacts in the persisted cache version")
source_root = Path(plan.get("dataset_root", "")).resolve()
inventory = plan.get("inventory") or {}
for phase in ("single", "random", "correlated"):
    for split in ("train", "val"):
        source = source_root / phase / split / "data.jsonl"
        try:
            stat = source.stat()
        except OSError:
            raise SystemExit(f"ERROR: missing raw IFGym source: {source}") from None
        expected = ((inventory.get(phase) or {}).get(split) or {})
        if (not source.is_file() or stat.st_size <= 0
                or {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
                != {key: expected.get(key) for key in ("bytes", "mtime_ns")}):
            raise SystemExit(f"ERROR: raw IFGym source changed since planning: {source}")
print(f"Validated shared IFGym dataset cache plan version {spec['version_id']}; artifacts will be checked inside the allocation.")
PY
        ;;
    *) echo "ERROR: invalid IFGYM_DEFER_DATASET_CACHE_VALIDATION value." >&2; exit 1 ;;
esac
if [[ "${MODEL}" == chonk ]]; then
    MODEL_DIR="${IFGYM_CHONK_MODEL_DIR:-${SCRATCH}/models/apertus2-chonk-lc-iter3576}"
    [[ -s "${MODEL_DIR}/config.json" && -s "${MODEL_DIR}/model.safetensors.index.json" && -s "${MODEL_DIR}/MODELING_SOURCE" ]] || {
        echo "Chonk is not fully staged in ${MODEL_DIR}; run experiments/grpo-chonk/stage_model.sh first." >&2
        exit 1
    }
    MODEL_CHECKOUT="${SCRATCH}/ifgym-nemo-rl-chonk-rollouts/nemo-rl"
else
    MODEL_DIR="${IFGYM_APERTUS_MODEL_DIR:-${IFGYM_APERTUS_MODEL_PATH:-${SCRATCH}/models/Apertus-8B-Instruct-2509}}"
    [[ -s "${MODEL_DIR}/config.json" ]] || {
        echo "Missing staged Apertus 8B checkpoint: ${MODEL_DIR}; stage it from the canonical Store model before submitting." >&2
        exit 1
    }
    MODEL_CHECKOUT="${SCRATCH}/ifgym-nemo-rl-8b-rollouts/nemo-rl"
fi
if [[ "${SITE:-}" == hangang && "${MODEL}" == apertus8b ]]; then
    IFGYM_UV_LINK_MODE="${IFGYM_UV_LINK_MODE:-hardlink}"
else
    IFGYM_UV_LINK_MODE="${IFGYM_UV_LINK_MODE:-copy}"
fi
export IFGYM_UV_LINK_MODE
printf 'defaults: %s\n' "${MODEL_RECIPE}" > "${TASK_DIR}/ifgym.yaml"
if [[ -n "${IFGYM_TRAIN_SCRIPT:-}" ]]; then
    yq w -i "${TASK_DIR}/ifgym.yaml" script "${IFGYM_TRAIN_SCRIPT}"
fi

export IFGYM_ROOT="${WORKSPACE_ROOT}"
export RL_DATA_DIR="${RL_DATA_DIR:-/capstor/store/cscs/swissai/infra01/users/${USER}/datasets}"
export IFGYM_PREPARED_CHECKOUT=1
export IFGYM_PROJECTS_DIR="${IFGYM_PROJECTS_DIR:-${SCRATCH}/ifgym-nemo-rl}"
export IFGYM_NEMO_RL_DIR="${IFGYM_NEMO_RL_DIR:-${MODEL_CHECKOUT}}"
[[ -f "${IFGYM_NEMO_RL_DIR}/.ifgym-patch-stack" ]] || {
    echo "Missing prepared checkout: ${IFGYM_NEMO_RL_DIR}" >&2
    echo "Prepare one with ${IFGYM_BACKEND_DIR}/prepare_checkout.sh before launching." >&2
    exit 1
}
if [[ -n "${IFGYM_JUDGE_ENV_ROOT:-}" ]]; then
    [[ "${SITE:-}" == hangang ]] || {
        echo "ERROR: IFGYM_JUDGE_ENV_ROOT is supported only on HANGANG." >&2
        exit 1
    }
    JUDGE_ENV_PYTHON="${IFGYM_RUNTIME_PYTHON:-${PY:-python3.11}}"
    "${JUDGE_ENV_PYTHON}" "${IFGYM_DIR}/judge_env.py" \
        --dotenv "${WORKSPACE_ROOT}/.env" \
        --secret-root "${IFGYM_JUDGE_ENV_ROOT}" \
        --scratch-root "${SCRATCH}" \
        --runtime-checkout "${IFGYM_NEMO_RL_DIR}" \
        --existing-roots "${NEMO_GYM_EXTRA_ROOTS:-}"
    export NEMO_GYM_EXTRA_ROOTS="${IFGYM_JUDGE_ENV_ROOT}${NEMO_GYM_EXTRA_ROOTS:+:${NEMO_GYM_EXTRA_ROOTS}}"
    while IFS= read -r config_path; do
        yq w -i "${TASK_DIR}/ifgym.yaml" 'env.nemo_gym.config_paths[+]' "${config_path}"
    done < <(yq r "${TASK_DIR}/resolved-task.yaml" 'env.nemo_gym.config_paths[*]')
    yq w -i "${TASK_DIR}/ifgym.yaml" 'env.nemo_gym.config_paths[+]' \
        "${IFGYM_JUDGE_ENV_ROOT}/env.yaml"
fi
export IFGYM_EDF_NAME="${IFGYM_EDF_NAME:-nemo-rl-ifgym-${MODEL}-rollouts}"
unset RECIPE
export DEBUG=0
export IFGYM_MODEL_PATH="${MODEL_DIR}"
export PARTITION="${PARTITION:-preemptable}"
export JOB_TIME="${JOB_TIME:-05:00:00}"
export RUN="${RUN:-ifgym-${MODEL}-$(date +%Y%m%d-%H%M%S-%N)}"
export IFGYM_UV_VENV_DIR="${IFGYM_UV_VENV_DIR:-${SCRATCH}/nemo-rl-apertus2/ifgym-venvs/${RUN}}"
export WANDB_PROJECT="${WANDB_PROJECT:-if-gym}"
export WANDB_ENTITY="${WANDB_ENTITY:-nutemmax-epfl}"
export WANDB_KEY_FILE="${WANDB_KEY_FILE:-${HOME}/.wandb_api_key}"

# Serialize setup and submission; the jobs can run concurrently afterwards.
mkdir -p "${SCRATCH}/nemo-rl-apertus2"
exec 9>"${SCRATCH}/nemo-rl-apertus2/ifgym-submit.lock"
flock 9
bash "${RL_INFRA_DIR}/run.sh" "${TASK_DIR}/ifgym.yaml" \
    "++env.nemo_gym.uv_venv_dir=${IFGYM_UV_VENV_DIR}" \
    "policy.model_name=${MODEL_DIR}" \
    "data.train.data_path=${TRAIN_FILE}" "data.validation.data_path=${VALIDATION_FILE}" "$@"
