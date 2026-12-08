#!/bin/bash
# setup.sh calls this to validate an immutable IF-Gym prepared checkout.
set -euo pipefail
expected_stack="$(cat "${PIN_FILE}" "${BACKEND_DIR}"/patches/ray-sub/*.patch "${BACKEND_DIR}"/patches/nemo-rl/*.patch | sha256sum | awk '{print $1}')"
[[ "$(git -C "${NEMO_RL_DIR}" rev-parse HEAD 2>/dev/null)" == "${NEMO_RL_COMMIT}" ]] \
    && [[ "$(cat "${NEMO_RL_DIR}/.ifgym-patch-stack" 2>/dev/null)" == "${expected_stack}" ]] \
    && grep -q 'class IFGymPerTurnGRPOAdvantageEstimator' "${NEMO_RL_DIR}/nemo_rl/algorithms/ifgym_grpo_adapter.py" \
    && grep -q 'RAY_SINGLE_SRUN' "${NEMO_RL_DIR}/ray.sub" \
    || { echo "ERROR: prepared IF-Gym checkout is stale; prepare a fresh runtime" >&2; exit 1; }
echo '== using prepared IF-Gym checkout without creating commits'
