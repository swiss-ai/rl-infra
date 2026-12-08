#!/bin/bash
# setup-gym.sh calls this with its Gym checkout to stage this expert's owned components.
set -euo pipefail
python3 "${EXPERT_DIR}/scripts/setup/stage-gym.py" "${IFGYM_ROOT}" "$1"
