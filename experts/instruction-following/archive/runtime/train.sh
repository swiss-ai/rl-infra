#!/usr/bin/env bash
# Unified entry point for the existing IFGym workflow and experiment recipes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUSTER=clariden MODEL=chonk-v3 DATASET_ROOT='' JOB_TIME='' NODES='' MODEL_PATH='' QOS=''
ROLLOUT_INTERVAL='' SETUP_INODE_BUDGET='' DATASET_ROOT_SET=0 DRY_RUN=0
PASSTHROUGH=()
CURRENT_USER="${USER:-}"
if [[ -z "${CURRENT_USER}" ]]; then CURRENT_USER="$(id -un)"; fi

usage() {
  cat <<'EOF'
Usage: train.sh --dataset-root PATH [options] [-- workflow.py options]
  --cluster clariden|kisti       Default: clariden
  --model apertus8b|chonk-v3      Default: chonk-v3
  --dataset-root PATH            Required generated IFGym dataset root
  --time D-HH:MM:SS|HH:MM:SS     Slurm walltime
  --nodes 11|14                  Eight trainer nodes plus three or six generation nodes
  --model-path PATH              Model path override
  --qos NAME                     Slurm QoS; Clariden defaults to highprio2 on partition highprio
  --rollout-save-interval N      Required for KISTI Chonk
  --setup-inode-budget N         Required for KISTI Chonk; Apertus defaults to 20000
  --dry-run                      Print full command without validating inputs
  --resume                       Resume the saved run; retain its model, data and checkpoints
  -h, --help                     Show this help
Use -- before workflow.py options that begin with an unknown option.
EOF
}

need_value() {
  if (($# < 2)) || [[ -z "$2" || "$2" == --* ]]; then
    echo "ERROR: $1 requires a value" >&2
    exit 2
  fi
}

while (($#)); do
  case "$1" in
    --cluster|--model|--dataset-root|--time|--nodes|--model-path|--qos|--rollout-save-interval|--setup-inode-budget)
      need_value "$1" "${2:-}"
      case "$1" in
        --cluster) CLUSTER="$2" ;;
        --model) MODEL="$2" ;;
        --dataset-root) DATASET_ROOT="$2"; DATASET_ROOT_SET=1 ;;
        --time) JOB_TIME="$2" ;;
        --nodes) NODES="$2" ;;
        --model-path) MODEL_PATH="$2" ;;
        --qos) QOS="$2" ;;
        --rollout-save-interval) ROLLOUT_INTERVAL="$2" ;;
        --setup-inode-budget) SETUP_INODE_BUDGET="$2" ;;
      esac
      shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --resume) PASSTHROUGH+=(--resume); shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; PASSTHROUGH+=("$@"); break ;;
    *) echo "ERROR: unknown option '$1'; use -- before workflow.py options" >&2; exit 2 ;;
  esac
done
((DATASET_ROOT_SET)) || { echo "ERROR: --dataset-root is required" >&2; exit 2; }

case "${CLUSTER}" in kisti|clariden) ;; *) echo "ERROR: --cluster must be kisti or clariden" >&2; exit 2;; esac
case "${MODEL}" in
  apertus1.5) MODEL=apertus8b ;;
  apertus8b|chonk-v3) ;;
  *) echo "ERROR: unsupported model: ${MODEL}" >&2; exit 2 ;;
esac
RESUME=0
for option in "${PASSTHROUGH[@]}"; do [[ "$option" != --resume ]] || RESUME=1; done

if [[ "$MODEL" != apertus8b ]]; then
  source "$SCRIPT_DIR/../../scripts/setup/chonk-models.sh"
fi
AUTO_STAGE_CHONK=0
if [[ "${MODEL}" == apertus8b ]]; then
  NODES="${NODES:-1}"
  [[ "${NODES}" == 1 ]] || { echo "ERROR: Apertus uses one node" >&2; exit 2; }
  WF_MODEL=apertus8b
else
  NODES="${NODES:-11}"
  [[ "$NODES" == 11 || "$NODES" == 14 ]] || { echo "ERROR: Chonk v3 supports 11 or 14 nodes" >&2; exit 2; }
  [[ -n "${ROLLOUT_INTERVAL}" || "${CLUSTER}" != kisti || "$RESUME" == 1 ]] || {
    echo "ERROR: KISTI Chonk requires --rollout-save-interval N" >&2; exit 2;
  }
  [[ -n "${SETUP_INODE_BUDGET}" || "${CLUSTER}" != kisti || "$RESUME" == 1 ]] || {
    echo "ERROR: KISTI Chonk requires --setup-inode-budget N measured for this run" >&2; exit 2;
  }
  WF_MODEL=chonk-v3
  [[ "$NODES" != 14 ]] || WF_MODEL=chonk-v3-14n
fi

if [[ "${CLUSTER}" == kisti ]]; then
  SITE=hangang
  JOB_TIME="${JOB_TIME:-${KISTI_JOB_TIME:-12:00:00}}"
  if [[ "$MODEL" == chonk-v3 ]]; then
    MODEL_PATH="${MODEL_PATH:-${KISTI_CHONK_MODEL_DIR:-${KISTI_CHONK_STAGE_DIR:-}}}"
    CHONK_EXPORT_SOURCE="${KISTI_CHONK_SOURCE:-}"
    if (( ! RESUME )) && [[ -z "$MODEL_PATH" ]]; then
      echo "ERROR: KISTI Chonk v3 requires --model-path or an explicit KISTI_CHONK_STAGE_DIR" >&2
      exit 2
    elif (( ! RESUME )) && [[ -n "$CHONK_EXPORT_SOURCE" && -n "${KISTI_CHONK_STAGE_DIR:-}" && -z "${KISTI_CHONK_MODEL_DIR:-}" ]]; then
      AUTO_STAGE_CHONK=1
    fi
  elif [[ "${MODEL}" == apertus8b ]]; then
    MODEL_PATH="${MODEL_PATH:-${KISTI_APERTUS_MODEL_DIR:-/scratch/${CURRENT_USER}/models/Apertus-8B-Instruct-2509}}"
  fi
  PARTITION="${KISTI_PARTITION:-intTest}"
  ACCOUNT="${KISTI_ACCOUNT:-in0138}"
  if [[ -n "${ROLLOUT_INTERVAL}" ]]; then
    [[ "${ROLLOUT_INTERVAL}" =~ ^[0-9]+$ ]] || { echo "ERROR: rollout interval must be a non-negative integer" >&2; exit 2; }
  fi
  if [[ "${MODEL}" == apertus8b ]]; then SETUP_INODE_BUDGET="${SETUP_INODE_BUDGET:-20000}"; fi
  if [[ -n "${SETUP_INODE_BUDGET}" ]]; then
    [[ "${SETUP_INODE_BUDGET}" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: setup inode budget must be a positive integer" >&2; exit 2; }
  fi
else
  SITE=alps
  JOB_TIME="${JOB_TIME:-12:00:00}"
  if [[ "${MODEL}" == apertus8b ]]; then
    MODEL_PATH="${MODEL_PATH:-${IFGYM_APERTUS_MODEL_DIR:-/capstor/store/cscs/swissai/infra01/reasoning/models/Apertus-8B-Instruct-2509}}"
  else
    MODEL_PATH="${MODEL_PATH:-${IFGYM_CHONK_MODEL_DIR:-$(ifgym_chonk_export_path clariden "$MODEL")}}"
  fi
  PARTITION="${CLARIDEN_PARTITION:-highprio}"
  QOS="${QOS:-${CLARIDEN_QOS:-highprio2}}"
  ACCOUNT="${CLARIDEN_ACCOUNT:-}"
fi

RUN_ID="${RUN_ID:-ifgym-${MODEL}-${CLUSTER}-$(date +%Y%m%d-%H%M%S)}"
CMD=("${SCRIPT_DIR}/workflow.py" --model "${WF_MODEL}" --mode full --dataset full
     --phases single multi --site "${SITE}" --partition "${PARTITION}"
     --job-time "${JOB_TIME}" --dataset-root "${DATASET_ROOT}" --run-id "${RUN_ID}")
if [[ -n "${ACCOUNT}" ]]; then CMD+=(--account "${ACCOUNT}"); fi
if [[ -n "${QOS}" ]]; then CMD+=(--qos "${QOS}"); fi
if [[ -n "${ROLLOUT_INTERVAL}" && "${CLUSTER}" == kisti && "${MODEL}" != apertus8b ]]; then
  CMD+=(--rollout-save-interval "${ROLLOUT_INTERVAL}")
fi

if [[ "${CLUSTER}" == kisti ]]; then
  CMD+=(--reusable-gym-environment)
  # If appsdata cannot hold the finished run, preserve it on scratch for a
  # separately approved transfer instead of blocking training or deleting it.
  CMD+=(--allow-unarchived)
fi

if [[ "${CLUSTER}" == kisti && "${MODEL}" == apertus8b ]]; then
  CMD+=(--single-allocation)
  [[ "${IFGYM_KISTI_SHARED_DATASET_CACHE:-1}" == 1 ]] && CMD+=(--shared-dataset-cache)
  [[ "${IFGYM_KISTI_EAGER_VLLM:-1}" == 1 ]] && CMD+=(--eager-vllm)
  CMD+=(--rollout-save-interval "${ROLLOUT_INTERVAL:-0}" --setup-inode-budget "${SETUP_INODE_BUDGET}")
elif [[ "${CLUSTER}" == kisti ]]; then
  [[ "${IFGYM_KISTI_SHARED_DATASET_CACHE:-1}" == 1 ]] && CMD+=(--shared-dataset-cache)
  [[ -z "${SETUP_INODE_BUDGET}" ]] || CMD+=(--setup-inode-budget "${SETUP_INODE_BUDGET}")
fi
CMD+=("${PASSTHROUGH[@]}")

if ((DRY_RUN)); then
  if [[ "${CLUSTER}" == kisti ]]; then
    PYTHON="${PY:-${IFGYM_PYTHON:-${HOME:-}/.venvs/ifgym/bin/python}}"
  else
    PYTHON="${PY:-${IFGYM_PYTHON:-${HOME}/miniconda3/envs/ifgym/bin/python}}"
  fi
  printf 'Would run: env'
  if [[ "${CLUSTER}" == kisti && -n "${KISTI_RUNTIME_CHECKOUT:-}" && -n "${KISTI_RUNTIME_PROJECTS_DIR:-}" ]]; then
    printf ' IFGYM_NEMO_RL_DIR=%q IFGYM_PROJECTS_DIR=%q IFGYM_RUNTIME_READY=1 IFGYM_RUNTIME_PYTHON=%q' \
      "$KISTI_RUNTIME_CHECKOUT" "$KISTI_RUNTIME_PROJECTS_DIR" "${IFGYM_RUNTIME_PYTHON:-$PYTHON}"
  fi
  if ((RESUME)); then
    :
  elif [[ "${MODEL}" == apertus8b ]]; then
    if [[ "${CLUSTER}" == kisti ]]; then printf ' KISTI_APERTUS_MODEL_DIR=%q' "${MODEL_PATH}"; fi
    printf ' IFGYM_APERTUS_MODEL_DIR=%q' "${MODEL_PATH}"
  else
    if [[ "${CLUSTER}" == kisti ]]; then printf ' KISTI_CHONK_MODEL_DIR=%q' "${MODEL_PATH}"; fi
    printf ' IFGYM_CHONK_MODEL_DIR=%q' "${MODEL_PATH}"
  fi
  printf ' %q' "${PYTHON}"
  printf ' %q' "${CMD[@]}"
  printf '\n'
  if ((RESUME)); then
    printf 'Resume uses the saved model, datasets and checkpoint paths.\n'
  elif [[ "${MODEL}" != apertus8b ]]; then
    printf 'Selected %s input: %s; GPU compatibility is unverified. Actual execution uses model validation.\n' "${MODEL}" "${MODEL_PATH}"
    if ((AUTO_STAGE_CHONK)); then
      printf 'If needed, one CPU job prepares a loading overlay from %s without copying weights.\n' "$CHONK_EXPORT_SOURCE"
    fi
  fi
  exit 0
fi

if [[ "${CLUSTER}" == kisti ]]; then
  source "${SCRIPT_DIR}/../../archive/kisti/runtime/kisti-env.sh"
  ifgym_kisti_ensure_yq
  # kisti-env clears inherited generic paths; restore only the runtime selected
  # and validated by launch_training.sh, preserving it in the saved run plan.
  if [[ -n "${KISTI_RUNTIME_CHECKOUT:-}" && -n "${KISTI_RUNTIME_PROJECTS_DIR:-}" ]]; then
    export IFGYM_NEMO_RL_DIR="$KISTI_RUNTIME_CHECKOUT" IFGYM_PROJECTS_DIR="$KISTI_RUNTIME_PROJECTS_DIR"
    export MEGATRON_DIR="$KISTI_RUNTIME_PROJECTS_DIR/megatron-lm-moe-apertus2"
    export BRIDGE_DIR="$KISTI_RUNTIME_PROJECTS_DIR/megatron-bridge-apertus2"
    export VLLM_RUNNER="${KISTI_RUNTIME_CHECKOUT}-vllm/gpu_model_runner.py"
    export VLLM_APERTUS2="${KISTI_RUNTIME_CHECKOUT}-vllm/apertus2.py"
    export IFGYM_RUNTIME_READY=1
  fi
  if (( ! RESUME )) && [[ "${MODEL}" == apertus8b ]]; then
    export KISTI_APERTUS_MODEL_DIR="${MODEL_PATH}" IFGYM_APERTUS_MODEL_DIR="${MODEL_PATH}"
  elif (( ! RESUME )); then
    export KISTI_CHONK_MODEL_DIR="${MODEL_PATH}" IFGYM_CHONK_MODEL_DIR="${MODEL_PATH}"
  fi
  PYTHON="$(ifgym_kisti_python)"
  ifgym_kisti_check_dependencies "${PYTHON}"
  if ((AUTO_STAGE_CHONK)); then
    ifgym_kisti_validate_inputs inputs-only "$DATASET_ROOT" "$PYTHON"
    KISTI_CHONK_VERSION="$MODEL" KISTI_CHONK_SOURCE="$CHONK_EXPORT_SOURCE" \
      KISTI_CHONK_STAGE_DIR="$MODEL_PATH" PY="$PYTHON" \
      bash "$SCRIPT_DIR/../../archive/kisti/setup/stage_chonk-kisti.sh"
  fi
  if ((RESUME)); then
    :
  elif [[ "${MODEL}" == apertus8b ]]; then
    ifgym_kisti_validate_inputs apertus8b "${DATASET_ROOT}" "${PYTHON}"
  else
    ifgym_kisti_validate_inputs chonk "${DATASET_ROOT}" "${PYTHON}"
  fi
  exec "${PYTHON}" "${CMD[@]}"
fi

if (( ! RESUME )); then
  if [[ "${MODEL}" == apertus8b ]]; then export IFGYM_APERTUS_MODEL_DIR="${MODEL_PATH}"; else export IFGYM_CHONK_MODEL_DIR="${MODEL_PATH}"; fi
fi
PYTHON="${PY:-${IFGYM_PYTHON:-${HOME}/miniconda3/envs/ifgym/bin/python}}"
exec "${PYTHON}" "${CMD[@]}"
