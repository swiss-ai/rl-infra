#!/usr/bin/env bash
set -euo pipefail

# ========================= EDIT YOUR SETTINGS HERE =========================
# Run with: bash rl-infra/experts/instruction-following/archive/kisti/runtime/launch_training.sh
CLUSTER="kisti"                  # "kisti" or "clariden".
MODEL="chonk-v3"                 # "apertus8b" remains available for the 8B debug reference.
DATASET_ROOT="/appsdata/hanint14/datasets/ifgym/outputs/rl-80000"
                                 # Dataset folder containing single/, random/, correlated/.
                                 # Clariden uses launch-clariden.sh and datasets under Capstor Store.
JOB_TIME="3-00:00:00"             # Slurm duration: HH:MM:SS or D-HH:MM:SS.
ACTION="submit"                 # "dry-run" = print command; "submit" = invoke training submission.
CHONK_NODES=11                   # 11 (8 trainer + 3 generation) or 14 (8 + 6).

# KISTI: reuse a valid source runtime automatically. If none exists, prepare
# one in a CPU Slurm job and wait for COMPLETED before attempting training.
# Warm launch: no preparation job. Cold launch: one CPU job, then training.
PREPARE_RUNTIME=true             # true or false; false validates/reuses only and never prepares sources.
RUNTIME_CHECKOUT=""              # Optional existing/custom checkout; empty selects automatically.
RUNTIME_PREP_TIME="00:30:00"      # CPU preparation allocation limit; no Python packages installed there.

# Optional model checkpoint override. Empty selects the documented checkpoint
# for MODEL and CLUSTER. KISTI v3 requires an explicit staged model path.
MODEL_PATH=""

# Detailed rollout output interval for Chonk. Zero disables payload dumps.
ROLLOUT_SAVE_INTERVAL="10" # save detailed rollout payloads every 10 training steps.

# Positive integer: scratch file-slot allowance checked against live quotas.
# Empty uses the current 20000 allowance for KISTI Apertus. For KISTI Chonk,
# fill this from measurements, including checkpoint writes and setup outputs.
SETUP_INODE_BUDGET="10000"

PARTITION="intTest"              # KISTI allocated intTest to our team; use it for Chonk.
ACCOUNT=""                       # Empty uses existing account defaults (in0138 / infra01).
RUN_NAME=""                      # Optional letters/digits/underscores/hyphens; empty auto-generates.

# KISTI uses an independent balanced 1000-row validation file; it does not
# reduce the full training set. Keep Clariden on the workflow's dataset default.
WORKFLOW_OPTIONS=()
if [[ "$CLUSTER" != "clariden" ]]; then
  WORKFLOW_OPTIONS+=(--validation-file "/scratch/${USER}/ifgym/validation-subsets/val1000-20261117-0009.jsonl")
fi
# Optional workflow.py settings can be appended here, for example --resume with
# the original RUN_NAME and saved settings.
# ======================== END OF EDITABLE SETTINGS ========================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESUME=false
for option in "${WORKFLOW_OPTIONS[@]}"; do [[ "$option" != --resume ]] || RESUME=true; done
if [[ "$CLUSTER" == kisti && "$MODEL" == chonk-v3 && "$RESUME" != true && -z "$MODEL_PATH" && -z "${KISTI_CHONK_MODEL_DIR:-}" && -z "${KISTI_CHONK_STAGE_DIR:-}" ]]; then
  echo 'Set an explicit KISTI Chonk v3 MODEL_PATH or KISTI_CHONK_STAGE_DIR before preparing a runtime' >&2
  exit 2
fi
ARGS=(--cluster "$CLUSTER" --model "$MODEL" --dataset-root "$DATASET_ROOT"
      --time "$JOB_TIME")
case "$PREPARE_RUNTIME" in
  true|false)
    if [[ "$CLUSTER" == kisti ]]; then
      RUNTIME_PYTHON="${PY:-/home01/${USER}/.venvs/ifgym/bin/python}"
      RUNTIME_ARGS=(--model "$MODEL" --account "${ACCOUNT:-${KISTI_ACCOUNT:-in0138}}"
                    --time "$RUNTIME_PREP_TIME")
      [[ -z "$RUNTIME_CHECKOUT" ]] || RUNTIME_ARGS+=(--checkout "$RUNTIME_CHECKOUT")
      [[ "$ACTION" != dry-run ]] || RUNTIME_ARGS+=(--dry-run)
      [[ "$PREPARE_RUNTIME" != false ]] || RUNTIME_ARGS+=(--existing-only)
      RUNTIME_JSON="$("$RUNTIME_PYTHON" "$SCRIPT_DIR/../../../../../../scripts/prepare_ifgym_runtime.py" "${RUNTIME_ARGS[@]}")"
      mapfile -t RUNTIME_PATHS < <("$RUNTIME_PYTHON" -c '
import json, sys
result = json.loads(sys.argv[1])
if result["status"] == "ready":
    for key in ("IFGYM_NEMO_RL_DIR", "IFGYM_PROJECTS_DIR"):
        print(result["env"][key])
' "$RUNTIME_JSON")
      if ((${#RUNTIME_PATHS[@]} == 2)); then
        export KISTI_RUNTIME_CHECKOUT="${RUNTIME_PATHS[0]}" KISTI_RUNTIME_PROJECTS_DIR="${RUNTIME_PATHS[1]}"
        export IFGYM_RUNTIME_PYTHON="$RUNTIME_PYTHON"
      elif [[ "$ACTION" != dry-run ]]; then
        echo "Runtime preparation did not return a validated source tree; training not submitted" >&2
        exit 2
      fi
    fi
    ;;
  *) echo "PREPARE_RUNTIME must be true or false" >&2; exit 2 ;;
esac
case "$MODEL" in
  chonk-v3)
    ARGS+=(--nodes "$CHONK_NODES")
    if [[ "$CLUSTER" == kisti && ( -z "$ROLLOUT_SAVE_INTERVAL" || -z "$SETUP_INODE_BUDGET" ) ]]; then
      echo "Set ROLLOUT_SAVE_INTERVAL and measured SETUP_INODE_BUDGET in launch_training.sh for KISTI Chonk (or select MODEL=apertus8b)." >&2
      exit 2
    fi
    ;;
esac
[[ -z "$MODEL_PATH" ]] || ARGS+=(--model-path "$MODEL_PATH")
[[ -z "$ROLLOUT_SAVE_INTERVAL" ]] || ARGS+=(--rollout-save-interval "$ROLLOUT_SAVE_INTERVAL")
[[ -z "$SETUP_INODE_BUDGET" ]] || ARGS+=(--setup-inode-budget "$SETUP_INODE_BUDGET")
case "$ACTION" in
  dry-run) ARGS+=(--dry-run) ;;
  submit) ;;
  *) echo 'ACTION must be "dry-run" or "submit"' >&2; exit 2 ;;
esac
case "$CLUSTER" in
  kisti)
    [[ -z "$PARTITION" ]] || export KISTI_PARTITION="$PARTITION"
    [[ -z "$ACCOUNT" ]] || export KISTI_ACCOUNT="$ACCOUNT"
    ;;
  clariden)
    [[ -z "$PARTITION" ]] || export CLARIDEN_PARTITION="$PARTITION"
    [[ -z "$ACCOUNT" ]] || export CLARIDEN_ACCOUNT="$ACCOUNT"
    ;;
esac
[[ -z "$RUN_NAME" ]] || export RUN_ID="$RUN_NAME"
if ((${#WORKFLOW_OPTIONS[@]})); then ARGS+=(-- "${WORKFLOW_OPTIONS[@]}"); fi
if [[ "$CLUSTER" == kisti && "$ACTION" == submit ]]; then
  exec "${PY:-/home01/${USER}/.venvs/ifgym/bin/python}" \
    "$SCRIPT_DIR/../../../../../../scripts/run_kisti_training.py" "${ARGS[@]}"
fi
EXPERT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
export PYTHONPATH="$SCRIPT_DIR:$EXPERT/archive/runtime${PYTHONPATH:+:$PYTHONPATH}"
exec bash "$EXPERT/archive/runtime/train.sh" "${ARGS[@]}"
