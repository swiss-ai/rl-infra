#!/bin/bash
# Setup check of a megatron-sft task before submitting it, in two levels:
#   bash backends/megatron-sft/config/check.sh <task.yaml>          login node, seconds: files and settings
#   DEEP=1 bash backends/megatron-sft/config/check.sh <task.yaml>   + a one-node job: check_mix.py on the data folder
# Login-node checks: recipe and base checkpoint (tracker or base_iteration), data folder, depth, glob and manifest,
# mix.json summary, validation folder/sets and trainer full-validation support, LR schedule (including WSD),
# EMA settings, tokenizer; then the launcher's DRY_RUN (job settings and Megatron arguments).
# Exits 1 on the first failed check.
set -euo pipefail

# --- Load site settings and configuration helpers ---
[[ $# -ge 1 ]] || { echo "Usage: $0 <task.yaml>" >&2; exit 1; }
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
resolve_file() {
    local p="$1"
    if [[ "${p}" == /* ]]; then echo "${p}"
    elif [[ -f "$(dirname "${TASK}")/${p}" ]]; then echo "$(dirname "${TASK}")/${p}"
    else echo "${ROOT}/${p}"
    fi
}

# --- Check recipe, base checkpoint, and training data ---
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

DATA="${SFT_DATA_ROOT:-$(key data.root)}"
[[ -n "${DATA}" && "${DATA}" != "???" ]] || bad "the task gives no data.root (set SFT_DATA_ROOT=<folder>)"
[[ "${DATA}" == /* ]] || DATA="${SFT_OUT}/data/${DATA}"
GLOB="${SFT_DATA_GLOB:-$(key data.glob)}"; GLOB="${GLOB:-tokens}"
DEPTH="${SFT_DATA_DEPTH:-$(key data.depth)}"; DEPTH="${DEPTH:-1}"
[[ -d "${DATA}" ]] || bad "data.root ${DATA} not found (build the mix: bash backends/megatron-sft/setup/mix.sh <spec>)"
n=$(find -L "${DATA}" -maxdepth "${DEPTH}" -type f -name "${GLOB}.bin" ! -name '*.loss_weights.bin' | wc -l)
if (( n > 0 )); then
    ok "data ${DATA}: ${n} prefix(es) ${GLOB} (depth ${DEPTH})"
else
    bad "no ${GLOB}.bin under ${DATA} (depth ${DEPTH})"
fi
if [[ -n "${DATA_MANIFEST+x}" ]]; then MANIFEST="${DATA_MANIFEST}"; else MANIFEST="$(key data.manifest)"; fi
if [[ -n "${MANIFEST}" ]]; then
    mf="$(resolve_file "${MANIFEST}")"
    if [[ -f "${mf}" ]]; then ok "data.manifest ${mf}"; else bad "data.manifest ${mf} not found"; fi
fi
if [[ -f "${DATA}/mix.json" ]]; then
    mix_summary="$(jq -r '
        if (.parts | type == "object" and length > 0) then
            [.parts | to_entries[] | "\(.key) \(.value.tokens // "?") tokens, loss share \(.value.share_loss_weight // "?")"] | join("; ")
        elif (.datasets | type == "object") then
            "\(.datasets | length) datasets, \(.trained_tokens // "?") trained tokens"
        else
            "present"
        end
    ' "${DATA}/mix.json")"
    ok "mix.json: ${mix_summary}"
    g="$(jq -r '.glob // empty' "${DATA}/mix.json")"
    [[ -z "${g}" || "${g}" == "${GLOB}" ]] || echo "  note  data.glob ${GLOB} narrows the mix's ${g}"
fi

# --- Check validation sets and trainer support ---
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
        if [[ -d "${VALID}" ]]; then
            m=$(find -L "${VALID}" -maxdepth 1 -type f -name '*.bin' ! -name '*.loss_weights.bin' | wc -l)
            if (( m > 0 )); then ok "validation ${VALID}: ${m} named set(s)"; else bad "no validation sets under ${VALID}"; fi
        else
            bad "validation.root ${VALID} not found"
        fi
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

# --- Check learning-rate schedule, EMA, and tokenizer ---
if [[ -n "${LR_SCHEDULE+x}" ]]; then SCHED="${LR_SCHEDULE}"; else SCHED="$(key lr.schedule)"; fi
SCHED="${SCHED:-cosine}"
case "${SCHED}" in cosine|constant|linear|inverse-square-root|WSD) ok "LR schedule ${SCHED}" ;; *) bad "lr.schedule ${SCHED}" ;; esac
if [[ "${SCHED}" == WSD ]]; then
    if [[ -n "${LR_WSD_DECAY_STYLE+x}" ]]; then WSD_STYLE="${LR_WSD_DECAY_STYLE}"; else WSD_STYLE="$(key lr.wsd_decay_style)"; fi
    WSD_STYLE="${WSD_STYLE:-cosine}"
    case "${WSD_STYLE}" in cosine|linear|exponential|minus_sqrt) ok "WSD decay style ${WSD_STYLE}" ;; *) bad "lr.wsd_decay_style ${WSD_STYLE}" ;; esac
    if [[ -n "${LR_WSD_DECAY_ITERS:-}" && -n "${LR_WSD_DECAY_FRACTION:-}" ]]; then
        bad "set either LR_WSD_DECAY_ITERS or LR_WSD_DECAY_FRACTION, not both"
    elif [[ -n "${LR_WSD_DECAY_ITERS+x}" || -n "${LR_WSD_DECAY_FRACTION+x}" ]]; then
        WSD_ITERS="${LR_WSD_DECAY_ITERS:-}"; WSD_FRAC="${LR_WSD_DECAY_FRACTION:-}"
    else
        WSD_ITERS=""; WSD_FRAC=""
        for _f in "${TASK}" "${RECIPE_FILE}"; do
            _wi="$(yq r "${_f}" lr.wsd_decay_iters)"; [[ "${_wi}" != null ]] || _wi=""
            _wf="$(yq r "${_f}" lr.wsd_decay_fraction)"; [[ "${_wf}" != null ]] || _wf=""
            if [[ -n "${_wi}" && -n "${_wf}" ]]; then
                bad "${_f} sets both lr.wsd_decay_iters and lr.wsd_decay_fraction"
            elif [[ -n "${_wi}" || -n "${_wf}" ]]; then
                WSD_ITERS="${_wi}"; WSD_FRAC="${_wf}"; break
            fi
        done
        unset _f _wi _wf
    fi
    if [[ -n "${WSD_ITERS}" ]]; then
        if [[ "${WSD_ITERS}" =~ ^[1-9][0-9]*$ ]]; then
            ok "WSD decay iters ${WSD_ITERS}"
        else
            bad "lr.wsd_decay_iters ${WSD_ITERS} not a positive integer"
        fi
    elif [[ -n "${WSD_FRAC}" ]]; then
        if [[ -n "${LR_WARMUP_FRACTION+x}" ]]; then WUP_FRAC="${LR_WARMUP_FRACTION}"; else WUP_FRAC="$(key lr.warmup_fraction)"; fi
        WUP_FRAC="${WUP_FRAC:-0.03}"
        if [[ "${WSD_FRAC}" =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$ ]] \
            && awk -v f="${WSD_FRAC}" 'BEGIN { exit !(f > 0 && f <= 1) }'; then
            awk -v w="${WUP_FRAC}" -v f="${WSD_FRAC}" 'BEGIN { exit !(w + f <= 1.0 + 1e-9) }' \
                || bad "lr.warmup_fraction (${WUP_FRAC}) + lr.wsd_decay_fraction (${WSD_FRAC}) > 1.0"
            ok "WSD decay fraction ${WSD_FRAC}"
        else
            bad "lr.wsd_decay_fraction ${WSD_FRAC} not a number in (0, 1]"
        fi
    elif [[ "${EVAL_ONLY:-0}" != 1 ]]; then
        bad "lr.schedule WSD requires lr.wsd_decay_iters or lr.wsd_decay_fraction"
    fi
    if [[ -d "${DIR}/.git" ]]; then
        if grep -rqs lr_wsd_decay_iters "${DIR}/megatron"; then
            ok "trainer ${COMMIT:0:9} has WSD schedule support"
        else
            bad "trainer ${COMMIT:0:9} lacks --lr-wsd-decay-iters"
        fi
    fi
fi
if [[ -n "${OVERRIDE_OPT_PARAM_SCHEDULER+x}" ]]; then OVR_SCHED="${OVERRIDE_OPT_PARAM_SCHEDULER}"; else OVR_SCHED="$(key lr.override_scheduler)"; fi
case "${OVR_SCHED}" in
    ""|0|false) ;;
    1|true) ok "override_opt_param_scheduler enabled" ;;
    *) bad "lr.override_scheduler ${OVR_SCHED} (expected 0/1/true/false)" ;;
esac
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

# --- Run launcher dry-run and optional deep mix check ---
echo "== DRY_RUN"
if [[ -d "${DIR}/.git" ]]; then
    dry_rc=0
    dry_out="$(DRY_RUN=1 bash "${BACKEND_DIR}/launch.sh" "${TASK}" 2>&1)" || dry_rc=$?
    if (( dry_rc != 0 )); then
        printf '%s\n' "${dry_out}" >&2
        bad "DRY_RUN failed (exit ${dry_rc})"
    fi
    printf '%s\n' "${dry_out}" | awk '/^=== Megatron argv/{done=1} !done{print}'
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
srun --ntasks=1 --environment="${SFT_EDF}" python3 "${HERE}/check_mix.py" "${DATA}" --glob "${GLOB}" --depth "${DEPTH}" \
    --seq-len "${SEQ_LEN:-$(key seq_len)}" --tokenizer "${TOKENIZER_MODEL}"
SBATCH
    echo "== deep check submitted: ${SFT_OUT}/logs/sft-check-$(basename "${DATA}")-<job>.out"
fi
