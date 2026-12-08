#!/usr/bin/env bash
# Shared HANGANG paths and runtime defaults for the KISTI IFGym wrappers.

if [[ -z "${BASH_VERSION:-}" ]]; then
    echo "ERROR: source kisti-env.sh from bash" >&2
    return 1
fi

IFGYM_KISTI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IFGYM_KISTI_INFRA="$(cd "${IFGYM_KISTI_DIR}/../../../../.." && pwd)"
export EXPERT_DIR="${IFGYM_KISTI_INFRA}/experts/instruction-following"
IFGYM_KISTI_USER="${USER:-$(id -un)}"
IFGYM_LOCAL_BIN="${HOME:-}/.local/bin"
if [[ -d "${IFGYM_LOCAL_BIN}" ]]; then
    PATH="${IFGYM_LOCAL_BIN}:${PATH}"
    export PATH
fi

# Do not let a loaded CSCS shell profile supply its generic account or filesystem paths.
SITE=hangang
unset ACCOUNT DEFAULT_PARTITION RUN_PARTITION SCRATCH PROJECTS_DIR SBATCH_EXTRA EXCLUDE_NODES
unset CONTAINER_RUNTIME SHARED CHONK_MODEL_SRC CHONK_MODEL_STAGE
unset APERTUS2_IMAGE_MASTER APERTUS2_IMAGE_WORK APERTUS2_REGISTRY
unset IMAGE_MASTER IMAGE_WORK IFGYM_IMAGE_WORK NEMO_RL_DIR IFGYM_NEMO_RL_DIR EDF_NAME IFGYM_EDF_NAME
unset IFGYM_PROJECTS_DIR IFGYM_ROOT
source "${IFGYM_KISTI_INFRA}/sites/hangang.env"

KISTI_ACCOUNT="${KISTI_ACCOUNT:-in0138}"
KISTI_PARTITION="${KISTI_PARTITION:-intTest}"
KISTI_SCRATCH="${KISTI_SCRATCH:-/scratch/${IFGYM_KISTI_USER}}"
KISTI_APPDATA="${KISTI_APPDATA:-/appsdata/${IFGYM_KISTI_USER}}"
KISTI_PROJECTS_DIR="${KISTI_PROJECTS_DIR:-/home01/${IFGYM_KISTI_USER}/projects}"
KISTI_DATASET_ROOT="${KISTI_DATASET_ROOT:-${KISTI_APPDATA}/datasets/ifgym/outputs/rl-v1}"
KISTI_RUN_ROOT="${KISTI_RUN_ROOT:-${KISTI_SCRATCH}/ifgym/runs}"
KISTI_ARCHIVE_ROOT="${KISTI_ARCHIVE_ROOT:-${KISTI_APPDATA}/ifgym/runs}"
KISTI_CHONK_SOURCE="${KISTI_CHONK_SOURCE:-${KISTI_SCRATCH}/models/chonk-lc-131k-v0.3-iter_0017903}"
KISTI_CHONK_MODEL_DIR="${KISTI_CHONK_MODEL_DIR:-${KISTI_SCRATCH}/models/chonk-lc-131k-v0.3-iter_0017903-ifgym}"
KISTI_APERTUS_MODEL_DIR="${KISTI_APERTUS_MODEL_DIR:-${KISTI_SCRATCH}/models/Apertus-8B-Instruct-2509}"
KISTI_IMAGE="${KISTI_IMAGE:-${APERTUS2_IMAGE_MASTER}}"
KISTI_IMAGE_WORK="${KISTI_IMAGE_WORK:-${KISTI_IMAGE}}"
IFGYM_WANDB_KEY_FILE="${IFGYM_WANDB_KEY_FILE:-${IFGYM_KISTI_INFRA}/../.secrets/wandb_api_key}"

export SITE=hangang ACCOUNT="${KISTI_ACCOUNT}" RUN_PARTITION="${KISTI_PARTITION}"
export SCRATCH="${KISTI_SCRATCH}" PROJECTS_DIR="${KISTI_PROJECTS_DIR}"
export IFGYM_PROJECTS_DIR="${KISTI_PROJECTS_DIR}"
export IFGYM_DATASET_ROOT="${KISTI_DATASET_ROOT}" IFGYM_OUTPUT_ROOT="${KISTI_RUN_ROOT}"
export IFGYM_ARCHIVE_ROOT="${KISTI_ARCHIVE_ROOT}" IFGYM_CHONK_MODEL_DIR="${KISTI_CHONK_MODEL_DIR}"
export IFGYM_APERTUS_MODEL_DIR="${KISTI_APERTUS_MODEL_DIR}"
export WANDB_KEY_FILE="${IFGYM_WANDB_KEY_FILE}"
export APERTUS2_IMAGE_MASTER="${KISTI_IMAGE}" APERTUS2_IMAGE_WORK="${KISTI_IMAGE_WORK}"
export IMAGE_MASTER="${KISTI_IMAGE}" IMAGE_WORK="${KISTI_IMAGE_WORK}" IFGYM_IMAGE_WORK="${KISTI_IMAGE_WORK}"

ifgym_kisti_ensure_yq() {
    local arch install_dir binary build_dir source_dir actual_commit
    case "$(uname -m)" in
        aarch64) arch=linux-arm64 ;;
        x86_64) arch=linux-amd64 ;;
        *) echo "ERROR: no pinned yq build for $(uname -m)." >&2; return 1 ;;
    esac
    if command -v yq >/dev/null 2>&1 && yq --version 2>/dev/null | grep -qx "yq version 3.4.1"; then
        return 0
    fi
    install_dir="${KISTI_SCRATCH}/ifgym/tools/yq-v3.4.1-${arch}"
    binary="${install_dir}/yq"
    if [[ ! -x "${binary}" ]] || ! "${binary}" --version 2>/dev/null | grep -qx "yq version 3.4.1"; then
        command -v git >/dev/null 2>&1 && command -v go >/dev/null 2>&1 || {
            echo "ERROR: IFGym requires yq v3.4.1; install git and Go or provide a compatible yq." >&2; return 1;
        }
        mkdir -p "${KISTI_SCRATCH}/ifgym/tools"
        build_dir="$(mktemp -d "${KISTI_SCRATCH}/ifgym/tools/.yq-build.XXXXXX")"
        source_dir="${build_dir}/source"
        if ! git clone --quiet --filter=blob:none --depth 1 --branch 3.4.1 https://github.com/mikefarah/yq.git "${source_dir}"; then
            rm -rf "${build_dir}"
            echo "ERROR: could not fetch the pinned yq v3.4.1 source." >&2; return 1;
        fi
        actual_commit="$(git -C "${source_dir}" rev-parse HEAD)"
        if [[ "${actual_commit}" != 6afc2e918934a5df90a14cd09fc122972fa8ff81 ]]; then
            rm -rf "${build_dir}"
            echo "ERROR: fetched yq source did not match the pinned v3.4.1 commit." >&2; return 1;
        fi
        if ! (cd "${source_dir}" && go build -trimpath -o "${build_dir}/yq" .); then
            rm -rf "${build_dir}"
            echo "ERROR: could not build the pinned yq v3.4.1 source." >&2; return 1;
        fi
        mkdir -p "${install_dir}"
        chmod 755 "${build_dir}/yq"
        mv -f "${build_dir}/yq" "${binary}.tmp"
        mv -f "${binary}.tmp" "${binary}"
        rm -rf "${build_dir}"
    fi
    PATH="${install_dir}:${PATH}"
    export PATH
}

ifgym_kisti_python() {
    local candidate version major minor venv
    if [[ -n "${PY:-}" ]]; then
        candidate="${PY}"
    elif [[ -n "${IFGYM_PYTHON:-}" ]]; then
        candidate="${IFGYM_PYTHON}"
    elif [[ -n "${KISTI_VENV_DIR:-${IFGYM_VENV_DIR:-}}" ]]; then
        venv="${KISTI_VENV_DIR:-${IFGYM_VENV_DIR:-}}"
        candidate="${venv}/bin/python"
    else
        for candidate in \
            "${IFGYM_KISTI_USER_HOME:-${HOME:-}/.venvs/ifgym}/bin/python" \
            "${KISTI_PROJECTS_DIR}/ifgym-venv/bin/python" \
            python3.11 python3.12 python3.13 python3; do
            [[ -x "${candidate}" ]] || command -v "${candidate}" >/dev/null 2>&1 || continue
            break
        done
    fi
    if [[ -z "${candidate:-}" ]] || ! command -v "${candidate}" >/dev/null 2>&1 && [[ ! -x "${candidate}" ]]; then
        echo "ERROR: no Python 3.11+ found; set PY to the IFGym virtualenv interpreter." >&2
        return 1
    fi
    version="$("${candidate}" --version 2>&1 | awk '{print $2}')" || {
        echo "ERROR: cannot run Python interpreter: ${candidate}" >&2; return 1;
    }
    IFS=. read -r major minor _ <<< "${version}"
    if [[ ! "${major:-}" =~ ^[0-9]+$ || ! "${minor:-}" =~ ^[0-9]+$ ]] || (( major < 3 || (major == 3 && minor < 11) )); then
        echo "ERROR: ${candidate} is Python ${version:-unknown}; IFGym requires Python 3.11+. Set PY to a compatible virtualenv." >&2
        return 1
    fi
    printf '%s\n' "${candidate}"
}

ifgym_kisti_check_dependencies() {
    local python="$1"
    "${python}" -c 'import yaml' >/dev/null 2>&1 || {
        echo "ERROR: PyYAML is missing from ${python}; use the prepared IFGym Python 3.11+ environment." >&2
        return 1
    }
}

ifgym_kisti_check_model_shards() {
    local model_dir="$1" python="$2"
    [[ -s "${model_dir}/model.safetensors.index.json" ]] || {
        echo "ERROR: model has no readable safetensors index: ${model_dir}/model.safetensors.index.json" >&2; return 1;
    }
    "${python}" - "${model_dir}" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
try:
    weights = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    if not isinstance(weights, dict) or not all(isinstance(name, str) for name in weights.values()):
        raise ValueError("weight_map must map tensor names to shard filenames")
    shards = set(weights.values())
    if not shards:
        raise ValueError("empty weight_map")
    for name in shards:
        path = root / name
        if Path(name).name != name or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing, invalid, or empty shard: {name}")
        with path.open("rb") as shard:
            shard.read(1)
except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
    print(f"ERROR: invalid or incomplete model shard index in {root}: {error}", file=sys.stderr)
    sys.exit(1)
PY
}

ifgym_kisti_check_chonk_model() {
    local model_dir="$1" python="$2"
    [[ -r "${model_dir}/config.json" && -s "${model_dir}/config.json" ]] || {
        echo "ERROR: cannot read a nonempty Chonk config: ${model_dir}/config.json (missing file or access denied)." >&2; return 1;
    }
    [[ -r "${model_dir}/MODELING_SOURCE" && -s "${model_dir}/MODELING_SOURCE" ]] || {
        echo "ERROR: Chonk HF export lacks a readable MODELING_SOURCE runtime marker: ${model_dir}" >&2
        echo "The export may exist but needs its user-owned IFGym loading overlay; run stage_chonk-kisti.sh for the selected version." >&2
        return 1
    }
    [[ "$(cat "${model_dir}/MODELING_SOURCE")" == "hfconverter c2ab4910948b" ]] || {
        echo "ERROR: Chonk model has incompatible modeling code: ${model_dir}/MODELING_SOURCE" >&2; return 1;
    }
    grep -q '"AutoModelForCausalLM": "modeling_apertus2.Apertus2ForCausalLM"' "${model_dir}/config.json" || {
        echo "ERROR: Chonk model config lacks the required AutoModelForCausalLM mapping: ${model_dir}/config.json" >&2; return 1;
    }
    ifgym_kisti_check_model_shards "${model_dir}" "${python}"
}

ifgym_kisti_validate_inputs() {
    local mode="$1" dataset_root="${2:-${KISTI_DATASET_ROOT}}" python="${3:-}" image="${KISTI_IMAGE_WORK}"
    case "$mode" in chonk|apertus8b|inputs-only) ;; *) echo "ERROR: unknown input validation mode: $mode" >&2; return 1;; esac
    [[ -d "${dataset_root}" ]] || { echo "ERROR: missing IFGym dataset directory: ${dataset_root}" >&2; return 1; }
    for split in single random correlated; do
        for part in train val test; do
            [[ -s "${dataset_root}/${split}/${part}/data.jsonl" ]] || {
                echo "ERROR: missing IFGym input: ${dataset_root}/${split}/${part}/data.jsonl" >&2; return 1;
            }
        done
    done
    [[ -f "${image}" ]] || { echo "ERROR: missing shared HANGANG image: ${image}; no image copy is started automatically." >&2; return 1; }
    if [[ "${mode}" == chonk ]]; then
        [[ -n "${python}" ]] || { echo "ERROR: Python interpreter is required to validate Chonk shards." >&2; return 1; }
        ifgym_kisti_check_chonk_model "${KISTI_CHONK_MODEL_DIR}" "${python}" || {
            echo "Set KISTI_CHONK_MODEL_DIR to the prepared Chonk v3 overlay, or stage the explicit v3 export with stage_chonk-kisti.sh." >&2
            return 1
        }
    elif [[ "${mode}" == apertus8b ]]; then
        [[ -s "${KISTI_APERTUS_MODEL_DIR}/config.json" ]] || {
            echo "ERROR: missing Apertus 8B config: ${KISTI_APERTUS_MODEL_DIR}/config.json; set KISTI_APERTUS_MODEL_DIR after staging the model." >&2; return 1;
        }
        [[ -n "${python}" ]] || { echo "ERROR: Python interpreter is required to validate Apertus 8B shards." >&2; return 1; }
        ifgym_kisti_check_model_shards "${KISTI_APERTUS_MODEL_DIR}" "${python}" || {
            echo "Set KISTI_APERTUS_MODEL_DIR to a valid staged Apertus 8B model." >&2; return 1;
        }
    fi
}
