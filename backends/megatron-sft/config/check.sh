#!/bin/bash
# Setup check of a megatron-sft task before submitting it, in two levels:
#   bash backends/megatron-sft/config/check.sh <task.yaml>          login node, seconds: files and settings
#   DEEP=1 bash backends/megatron-sft/config/check.sh <task.yaml>   + a one-node job: check_mix.py on the data folder
# Login-node checks: recipe and base checkpoint (tracker or base_iteration), data folder and glob, a parts mix's
# mix.json, the validation folder and a trainer commit with full validation (validation.root), the LR schedule, the
# EMA tool (ema.alpha), the tokenizer; then the launcher's DRY_RUN (job settings and Megatron arguments).
# Exits 1 on the first failed check. Interleaved NTP rounds, docs/interleaved-ntp.md.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$(cd "${HERE}/.." && pwd)"
ROOT="$(cd "${BACKEND_DIR}/../.." && pwd)"
TASK="$(realpath "$1")"
source "${ROOT}/sites/load.sh" && rl_infra_load
ok() { echo "  ok    $*"; }
bad() { echo "  FAIL  $*" >&2; exit 1; }
key() { local f v; for f in "${TASK}" "${RECIPE_FILE}"; do v="$(yq r "${f}" "$1")"; [[ -n "${v}" && "${v}" != null ]] && { echo "${v}"; return; }; done; }

echo "== ${TASK}"
RECIPE_FILE="$(yq r "${TASK}" recipe)"; [[ "${RECIPE_FILE}" == /* ]] || RECIPE_FILE="${ROOT}/${RECIPE_FILE}"
[[ -f "${RECIPE_FILE}" && "$(yq r "${RECIPE_FILE}" backend)" == megatron-sft ]] && ok "recipe ${RECIPE_FILE#"${ROOT}"/}" || bad "recipe ${RECIPE_FILE} (backend megatron-sft)"
BASE="${BASE_CKPT_DIR:-$(key base_checkpoint)}"; ITER="${BASE_CKPT_ITER:-$(key base_iteration)}"
if [[ "${BASE}" == none ]]; then ok "base: random weights (none)"
elif [[ -f "${BASE}/latest_checkpointed_iteration.txt" ]]; then ok "base ${BASE} (tracker $(cat "${BASE}/latest_checkpointed_iteration.txt"))"
elif [[ -n "${ITER}" && -d "${BASE}/iter_$(printf %07d "${ITER}")" ]]; then ok "base ${BASE} iteration ${ITER}"
else bad "base checkpoint ${BASE}: no tracker file and no iter_<base_iteration>"; fi
DATA="${SFT_DATA_ROOT:-$(key data.root)}"; [[ "${DATA}" == /* ]] || DATA="${SFT_OUT}/data/${DATA}"
GLOB="${SFT_DATA_GLOB:-$(key data.glob)}"; GLOB="${GLOB:-tokens}"
[[ -d "${DATA}" ]] || bad "data.root ${DATA} not found (build the mix: bash backends/megatron-sft/setup/mix.sh <spec>)"
n=$(find -L "${DATA}" -maxdepth 1 -type f -name "${GLOB}.bin" | wc -l)
(( n > 0 )) && ok "data ${DATA}: ${n} prefix(es) ${GLOB}" || bad "no ${GLOB}.bin under ${DATA}"
if [[ -f "${DATA}/mix.json" ]]; then
    ok "mix.json: $(jq -r '[.parts // {} | to_entries[] | "\(.key) \(.value.tokens // "?") tokens, loss share \(.value.share_loss_weight // "?")"] | join("; ")' "${DATA}/mix.json")"
    g="$(jq -r '.glob // empty' "${DATA}/mix.json")"
    [[ -z "${g}" || "${g}" == "${GLOB}" ]] || bad "data.glob ${GLOB} differs from the mix's ${g}"
fi
VALID="${VALID_DATA_ROOT:-$(key validation.root)}"
if [[ -n "${VALID}" ]]; then
    [[ "${VALID}" == mix ]] && VALID="${DATA}/validation"; [[ "${VALID}" == /* ]] || VALID="${SFT_OUT}/data/${VALID}"
    m=$(find -L "${VALID}" -maxdepth 1 -type f -name '*.bin' ! -name '*.loss_weights.bin' 2>/dev/null | wc -l)
    (( m > 0 )) && ok "validation ${VALID}: ${m} named set(s)" || bad "no validation sets under ${VALID}"
    COMMIT="$(key megatron_commit)"; COMMIT="${COMMIT:-${MEGATRON_SFT_COMMIT}}"
    DIR="${MEGATRON_SFT_DIR}"; [[ "${COMMIT}" == "${MEGATRON_SFT_COMMIT}" ]] || DIR="${MEGATRON_SFT_DIR}-${COMMIT:0:9}"
    if [[ -d "${DIR}/.git" ]]; then
        git -C "${DIR}" grep -q -- "--multiple-validation-sets" "${COMMIT}" -- megatron/training/arguments.py \
            && ok "trainer ${COMMIT:0:9} has full validation with named sets" \
            || bad "trainer ${COMMIT:0:9} lacks --multiple-validation-sets (set megatron_commit, e.g. 6351f82b5)"
    else
        echo "  note  trainer ${COMMIT:0:9} not cloned yet (${DIR}); the launch clones it"
    fi
fi
SCHED="${LR_SCHEDULE:-$(key lr.schedule)}"; SCHED="${SCHED:-cosine}"
case "${SCHED}" in cosine|constant|linear|inverse-square-root) ok "LR schedule ${SCHED}" ;; *) bad "lr.schedule ${SCHED}" ;; esac
ALPHA="${EMA_ALPHA:-$(key ema.alpha)}"
if [[ -n "${ALPHA}" ]]; then
    awk -v a="${ALPHA}" 'BEGIN { exit !(a > 0 && a <= 1) }' && ok "EMA alpha ${ALPHA} (every $(key save_interval) steps)" || bad "ema.alpha ${ALPHA} not in (0, 1]"
    [[ "${SCHED}" == constant ]] || echo "  note  EMA with LR schedule ${SCHED}: the EMA is meant for the constant schedule"
fi
[[ -f "${TOKENIZER_MODEL}/tokenizer.json" ]] && ok "tokenizer ${TOKENIZER_MODEL}" || bad "tokenizer ${TOKENIZER_MODEL} (run setup/setup.sh)"
echo "== DRY_RUN"
DRY_RUN=1 bash "${BACKEND_DIR}/launch.sh" "${TASK}" | tail -n +1 | sed -n '1,25p'
if [[ "${DEEP:-0}" == 1 ]]; then
    mkdir -p "${SFT_OUT}/logs"
    read -r -a extra <<< "${CHECK_SBATCH_EXTRA:-}"   # e.g. CHECK_PARTITION=highprio CHECK_SBATCH_EXTRA=--qos=highprio2
    sbatch ${extra[@]+"${extra[@]}"} --nodes=1 --time=00:30:00 --account="${ACCOUNT}" --partition="${CHECK_PARTITION:-debug}" \
        --job-name="sft-check-$(basename "${DATA}")" --output="${SFT_OUT}/logs/%x-%j.out" <<SBATCH
#!/bin/bash
srun --ntasks=1 --environment="${SFT_EDF}" python3 "${HERE}/check_mix.py" "${DATA}" --glob "${GLOB}" \
    --seq-len "$(key seq_len)" --tokenizer "${TOKENIZER_MODEL}"
SBATCH
    echo "== deep check submitted: ${SFT_OUT}/logs/sft-check-$(basename "${DATA}")-<job>.out"
fi
