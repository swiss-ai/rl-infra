#!/bin/bash
# Setup check of a megatron-sft task before submitting it, in two levels:
#   bash backends/megatron-sft/config/check.sh <task.yaml>          login node, seconds: files and settings
#   DEEP=1 bash backends/megatron-sft/config/check.sh <task.yaml>   + a one-node job: check_mix.py on the data folder
# Login-node checks: recipe and base checkpoint (tracker or base_iteration), data folder, depth and glob, a parts
# mix's mix.json, validation folder/sets and trainer full-validation support, dataset_loss_groups trainer support,
# LR schedule, EMA settings, tokenizer; then the launcher's DRY_RUN (job settings and Megatron arguments).
# Exits 1 on the first failed check. Interleaved NTP rounds, docs/interleaved-ntp.md.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$(cd "${HERE}/.." && pwd)"
ROOT="$(cd "${BACKEND_DIR}/../.." && pwd)"
TASK="$(realpath "$1")"
LAUNCH_MEGATRON_SFT_COMMIT="${MEGATRON_SFT_COMMIT-}"
# shellcheck source=/dev/null
source "${ROOT}/sites/load.sh" && rl_infra_load
ok() { echo "  ok    $*"; }
bad() { echo "  FAIL  $*" >&2; exit 1; }
key() { local f v; for f in "${TASK}" "${RECIPE_FILE}"; do v="$(yq r "${f}" "$1")"; [[ -n "${v}" && "${v}" != null ]] && { echo "${v}"; return; }; done; return 0; }
key_list() {
    local f v
    for f in "${TASK}" "${RECIPE_FILE}"; do
        v="$(yq r "${f}" "${1}[*]")"
        [[ -n "${v}" && "${v}" != null ]] && { printf '%s' "${v}" | tr '\n' ' ' | sed -E 's/^ +| +$//g'; return; }
        v="$(yq r "${f}" "$1")"
        [[ -n "${v}" && "${v}" != null ]] && { printf '%s' "${v}"; return; }
    done
    return 0
}
resolve_file() {
    local p="$1"
    if [[ "${p}" == /* ]]; then echo "${p}"
    elif [[ -f "$(dirname "${TASK}")/${p}" ]]; then echo "$(dirname "${TASK}")/${p}"
    else echo "${ROOT}/${p}"
    fi
}

echo "== ${TASK}"
RECIPE_FILE="${RECIPE:-$(yq r "${TASK}" recipe)}"
[[ "${RECIPE_FILE}" == /* ]] || RECIPE_FILE="${ROOT}/${RECIPE_FILE}"
if [[ -f "${RECIPE_FILE}" && "$(yq r "${RECIPE_FILE}" backend)" == megatron-sft ]]; then
    ok "recipe ${RECIPE_FILE#"${ROOT}"/}"
else
    bad "recipe ${RECIPE_FILE} (backend megatron-sft)"
fi

BASE="${BASE_CKPT_DIR:-$(key base_checkpoint)}"
ITER="${BASE_CKPT_ITER:-$(key base_iteration)}"
if [[ "${BASE}" == none ]]; then
    ok "base: random weights (none)"
elif [[ -f "${BASE}/latest_checkpointed_iteration.txt" ]]; then
    ok "base ${BASE} (tracker $(cat "${BASE}/latest_checkpointed_iteration.txt"))"
elif [[ -n "${ITER}" && -d "${BASE}/iter_$(printf %07d "$((10#${ITER}))")" ]]; then
    ok "base ${BASE} iteration ${ITER}"
else
    bad "base checkpoint ${BASE}: no tracker file and no iter_<base_iteration>"
fi

DATA="${SFT_DATA_ROOT:-$(key data.root)}"; [[ "${DATA}" == /* ]] || DATA="${SFT_OUT}/data/${DATA}"
GLOB="${SFT_DATA_GLOB:-$(key data.glob)}"; GLOB="${GLOB:-tokens}"
DEPTH="${SFT_DATA_DEPTH:-$(key data.depth)}"; DEPTH="${DEPTH:-1}"
[[ -d "${DATA}" ]] || bad "data.root ${DATA} not found (build the mix: bash backends/megatron-sft/setup/mix.sh <spec>)"
n=$(find -L "${DATA}" -maxdepth "${DEPTH}" -type f -name "${GLOB}.bin" | wc -l)
if (( n > 0 )); then
    ok "data ${DATA}: ${n} prefix(es) ${GLOB} (depth ${DEPTH})"
else
    bad "no ${GLOB}.bin under ${DATA} (depth ${DEPTH})"
fi
if [[ -f "${DATA}/mix.json" ]]; then
    ok "mix.json: $(jq -r '((if .subset_mode then ["subset_mode=\(.subset_mode)"] else [] end) + [.parts // {} | to_entries[] | "\(.key) \(.value.tokens // "?") tokens, loss share \(.value.share_loss_weight // "?")"]) | join("; ")' "${DATA}/mix.json")"
    g="$(jq -r '.glob // empty' "${DATA}/mix.json")"
    [[ -z "${g}" || "${g}" == "${GLOB}" ]] || echo "  note  data.glob ${GLOB} narrows the mix's ${g}"
fi

COMMIT="${LAUNCH_MEGATRON_SFT_COMMIT:-$(key megatron_commit)}"; COMMIT="${COMMIT:-${MEGATRON_SFT_COMMIT}}"
DIR="${MEGATRON_SFT_DIR}"
[[ "${COMMIT}" == "${MEGATRON_SFT_COMMIT}" ]] || DIR="${PROJECTS_DIR}/megatron-lm-moe-ap-sft-${COMMIT:0:9}"

VMODE="${VALIDATION_MODE-$(key validation.mode)}"
if [[ "${VMODE}" == off ]]; then
    ok "validation: off"
else
    if [[ -n "${VALID_ROOT+x}" ]]; then VALID="${VALID_ROOT}"
    elif [[ -n "${VALID_DATA_ROOT+x}" ]]; then VALID="${VALID_DATA_ROOT}"
    else VALID="$(key validation.root)"
    fi
    if [[ -n "${VALID_SETS+x}" ]]; then VSETS="${VALID_SETS}"; else VSETS="$(key validation.sets)"; fi
    if [[ -n "${VSETS}" ]]; then
        vsets_file="$(resolve_file "${VSETS}")"
        if [[ -f "${vsets_file}" ]]; then ok "validation.sets ${vsets_file}"; else bad "validation.sets ${vsets_file} not found"; fi
    elif [[ -n "${VALID}" ]]; then
        [[ "${VALID}" == mix ]] && VALID="${DATA}/validation"
        [[ "${VALID}" == /* ]] || VALID="${SFT_OUT}/data/${VALID}"
        m=$(find -L "${VALID}" -maxdepth 1 -type f -name '*.bin' ! -name '*.loss_weights.bin' 2>/dev/null | wc -l)
        if (( m > 0 )); then ok "validation ${VALID}: ${m} named set(s)"; else bad "no validation sets under ${VALID}"; fi
    fi
    if [[ -n "${VALID}" || -n "${VSETS}" ]]; then
        if [[ -d "${DIR}/.git" ]]; then
            if grep -rqs multiple_validation_sets "${DIR}/megatron"; then
                ok "trainer ${COMMIT:0:9} has full validation with named sets"
            else
                bad "trainer ${COMMIT:0:9} lacks --multiple-validation-sets"
            fi
        else
            echo "  note  trainer ${COMMIT:0:9} not cloned yet (${DIR}); the launch clones it"
        fi
    fi
fi

if [[ -n "${DATASET_LOSS_GROUPS+x}" ]]; then LOSS_GROUPS="${DATASET_LOSS_GROUPS}"; else LOSS_GROUPS="$(key_list dataset_loss_groups)"; fi
if [[ -n "${LOSS_GROUPS}" ]]; then
    ok "dataset_loss_groups: ${LOSS_GROUPS}"
    if [[ -d "${DIR}/.git" ]]; then
        if grep -rqs log_dataset_loss_groups "${DIR}/megatron"; then
            ok "trainer ${COMMIT:0:9} has --log-dataset-loss-groups"
        else
            bad "trainer ${COMMIT:0:9} lacks --log-dataset-loss-groups (set megatron_commit to a commit with Megatron-LM-MoE#166)"
        fi
    else
        echo "  note  trainer ${COMMIT:0:9} not cloned yet (${DIR}); verify it includes --log-dataset-loss-groups"
    fi
fi

SCHED="${LR_SCHEDULE:-$(key lr.schedule)}"; SCHED="${SCHED:-cosine}"
case "${SCHED}" in cosine|constant|linear|inverse-square-root) ok "LR schedule ${SCHED}" ;; *) bad "lr.schedule ${SCHED}" ;; esac
if [[ -n "${EMA_ALPHA+x}" ]]; then ALPHA="${EMA_ALPHA}"; else ALPHA="$(key ema.alpha)"; fi
if [[ -n "${ALPHA}" ]]; then
    if [[ "${ALPHA}" =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$ ]] \
        && awk -v a="${ALPHA}" 'BEGIN { exit !(a > 0 && a <= 1) }'; then
        ok "EMA alpha ${ALPHA} (every ${SAVE_INTERVAL:-$(key save_interval)} steps)"
    else
        bad "ema.alpha ${ALPHA} not a number in (0, 1]"
    fi
    [[ "${SCHED}" == constant ]] || echo "  note  EMA with LR schedule ${SCHED}: the EMA is meant for the constant schedule"
fi
if [[ -f "${TOKENIZER_MODEL}/tokenizer.json" ]]; then
    ok "tokenizer ${TOKENIZER_MODEL}"
else
    bad "tokenizer ${TOKENIZER_MODEL} (run setup/setup.sh)"
fi

echo "== DRY_RUN"
if [[ -d "${DIR}/.git" ]]; then
    DRY_RUN=1 bash "${BACKEND_DIR}/launch.sh" "${TASK}" | sed -n '1,30p'
else
    echo "  note  skipping DRY_RUN: trainer ${COMMIT:0:9} not cloned yet (${DIR}); run setup/setup.sh first"
fi
if [[ "${DEEP:-0}" == 1 ]]; then
    mkdir -p "${SFT_OUT}/logs"
    read -r -a extra <<< "${CHECK_SBATCH_EXTRA:-}"   # e.g. CHECK_PARTITION=highprio CHECK_SBATCH_EXTRA=--qos=highprio2
    sbatch ${extra[@]+"${extra[@]}"} --nodes=1 --time=00:30:00 --account="${ACCOUNT}" --partition="${CHECK_PARTITION:-debug}" \
        --job-name="sft-check-$(basename "${DATA}")" --output="${SFT_OUT}/logs/%x-%j.out" <<SBATCH
#!/bin/bash
set -euo pipefail
srun --ntasks=1 --environment="${SFT_EDF}" python3 "${HERE}/check_mix.py" "${DATA}" --glob "${GLOB}" \
    --depth "${DEPTH}" --seq-len "${SEQ_LEN:-$(key seq_len)}" --tokenizer "${TOKENIZER_MODEL}"
SBATCH
    echo "== deep check submitted: ${SFT_OUT}/logs/sft-check-$(basename "${DATA}")-<job>.out"
fi
