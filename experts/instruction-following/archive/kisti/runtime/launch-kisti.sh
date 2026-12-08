#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
export PYTHONPATH="$SCRIPT_DIR:$EXPERT/archive/runtime${PYTHONPATH:+:$PYTHONPATH}"
exec bash "$EXPERT/archive/runtime/train.sh" --cluster kisti "$@"
