#!/bin/bash
# One interleaved RL/NTP round (docs/interleaved-ntp.md) as a chain of Slurm jobs, each waiting for the ones it reads:
#   1. RL     one run per expert task from HF(M_k), with the rollout dump on            run.sh <task>
#   2. traces each run's correct rollouts -> a trace dataset <ROUND>-<expert>          setup/traces.sh
#   3. mix    traces + documents + SFT replay (MIX_TEMPLATE, r0- -> <ROUND>-)          setup/mix.sh
#   4. NTP    from M_k (Megatron), on the mix; EMA of its checkpoints if EMA_ALPHA      run.sh <NTP task>
#   5. export M_{k+1} (the last checkpoint, or the EMA) -> HF for the next round         shared/sft-checkpoint/export_kda.sh
#   ROUND=r0 bash shared/scripts/ntp/round.sh                      round 0 from MiniChonk SFT iteration 4,440
#   ROUND=r1 MODEL_HF=<export of M_1> MODEL_MEGATRON=<checkpoint root of M_1> bash shared/scripts/ntp/round.sh
#   DRY_RUN=1 ROUND=r0 bash shared/scripts/ntp/round.sh            the commands only
#   START=traces ROUND=r0 bash shared/scripts/ntp/round.sh         from a later stage (traces, mix, ntp or export),
#                                                                  the earlier stages' outputs already on disk
# Settings: EXPERTS (task files, default the STEM traces task), TRACE_ARGS (traces.py options), MIX_TEMPLATE,
# NTP_TASK, LR_SCHEDULE / EMA_ALPHA (as for run.sh), RL_SIZE. Job ids go to ${SFT_OUT}/ntp/rounds/<ROUND>.jobs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
BACKEND_DIR="${ROOT}/backends/megatron-sft"
source "${ROOT}/sites/load.sh" && rl_infra_load
: "${ROUND:?ROUND=<name, e.g. r0>}"
MODEL_HF="${MODEL_HF:-/capstor/store/cscs/swissai/infra01/models/SFT/minichonk-5b-sft-iter4440}"
MODEL_MEGATRON="${MODEL_MEGATRON:-/capstor/store/cscs/swissai/infra01/models/SFT/minichonk-5b-sft-megatron/kda-5b-v03hp-full-20261201}"
EXPERTS="${EXPERTS:-experts/stem/dev/minichonk-traces.yaml}"
TRACE_ARGS="${TRACE_ARGS:---min-reward 1.0 --max-per-prompt 2}"
MIX_TEMPLATE="${MIX_TEMPLATE:-shared/sft/mixes/minichonk-ntp-r0.yaml}"
NTP_TASK="${NTP_TASK:-shared/sft/minichonk-ntp-r0.yaml}"
START="${START:-rl}"
# Every job of the round on highprio with the infra01 QOS highprio2 (never preemptable): PART and QOS replace them.
PART="${PART:-highprio}"; QOS="${QOS:---qos=highprio2}"
export TRACE_PARTITION="${PART}" TRACE_SBATCH_EXTRA="${QOS}" MIX_PARTITION="${PART}" MIX_SBATCH_EXTRA="${QOS}" \
    EMA_PARTITION="${PART}" EMA_SBATCH_EXTRA="${QOS}" EXPORT_PARTITION="${PART}" EXPORT_SBATCH_EXTRA="${QOS}"
STATE="${SFT_OUT}/ntp/rounds"; mkdir -p "${STATE}"
JOBS="${STATE}/${ROUND}.jobs"
run() {   # DRY_RUN=1: print the command with the settings it gets from the environment, run nothing
    if [[ -n "${DRY_RUN:-}" ]]; then
        local v env=""
        for v in RUN SFT_EXPORT PARTITION SBATCH_EXTRA AFTER NAME DUMP SRC OUT BASE_CKPT_DIR BASE_CKPT_ITER SFT_DATA_ROOT; do
            [[ -n "${!v:-}" ]] && env+="${v}=${!v} "
        done
        printf '[dry] %s%s\n' "${env}" "$*" >&2; echo DRY
    else
        "$@"
    fi
}
stage_on() { local order=(rl traces mix ntp export) s; for s in "${order[@]}"; do [[ "${s}" == "${START}" ]] && return 0; [[ "${s}" == "$1" ]] && return 1; done; return 1; }
jobid() { grep -oE '(Submitted batch job|job) [0-9]+' | grep -oE '[0-9]+' | head -1; }
echo "round ${ROUND}: M_k ${MODEL_HF} (HF), ${MODEL_MEGATRON} (Megatron); experts ${EXPERTS}; from stage ${START}" | tee -a "${JOBS}"
cd "${ROOT}"

TRACE_JOBS=()
TRACE_NAMES=()
for task in ${EXPERTS}; do
    expert="$(echo "${task}" | sed -E 's#^experts/([^/]+)/.*#\1#')"
    run_name="ntp-${ROUND}-${expert}"
    TRACE_NAMES+=("${ROUND}-${expert}")
    rl_job=""
    if stage_on rl; then
        out="$(RUN="${run_name}" SFT_EXPORT="${MODEL_HF}" PARTITION="${PART}" SBATCH_EXTRA="${QOS}" ${RL_SIZE:+SIZE="${RL_SIZE}"} \
            run bash run.sh "${task}" 2>&1 | tee /dev/stderr)"
        rl_job="$(echo "${out}" | jobid || true)"; [[ "${out}" == *DRY ]] && rl_job=DRY
        [[ -n "${rl_job}" ]] || { echo "ERROR: no job id from run.sh ${task}" >&2; exit 1; }
        echo "rl ${expert}: job ${rl_job}, run ${run_name}" | tee -a "${JOBS}"
    fi
    if stage_on traces; then
        # shellcheck disable=SC2086
        out="$(AFTER="${rl_job/DRY/}" NAME="${ROUND}-${expert}" DUMP="${NEMO_RL_OUT:-${SCRATCH}/nemo-rl}/logs/${run_name}" \
            run bash "${BACKEND_DIR}/setup/traces.sh" ${TRACE_ARGS} 2>&1 | tee /dev/stderr)"
        tj="$(echo "${out}" | jobid || true)"; [[ "${out}" == *DRY ]] && tj=DRY
        TRACE_JOBS+=("${tj}")
        echo "traces ${expert}: job ${tj}" | tee -a "${JOBS}"
    fi
done

mix_job=""
MIX_NAME="minichonk-ntp-${ROUND}"
if stage_on mix; then
    spec="${SFT_OUT}/configs/ntp-${ROUND}-mix.yaml"
    # The template's trace datasets are r0-<expert>; this round's are <ROUND>-<expert> for the experts run here.
    { sed -e "s/^name: .*/name: ${MIX_NAME}/" "${MIX_TEMPLATE}" | awk -v round="${ROUND}" -v names="${TRACE_NAMES[*]}" '
        BEGIN { n = split(names, keep, " "); for (i = 1; i <= n; i++) want[keep[i]] = 1 }
        /^  traces:/ { in_traces = 1 } /^  [a-z]+:/ && !/^  traces:/ { in_traces = 0 }
        in_traces && /^      r0-[a-z-]+: / { sub(/r0-/, round "-"); name = $1; sub(/:$/, "", name); if (!(name in want)) next }
        { print }'; } > "${spec}"
    after="$(IFS=:; echo "${TRACE_JOBS[*]-}" | sed 's/DRY//g; s/^:*//; s/:*$//')"
    out="$(AFTER="${after}" run bash "${BACKEND_DIR}/setup/mix.sh" "${spec}" 2>&1 | tee /dev/stderr)"
    mix_job="$(echo "${out}" | jobid || true)"; [[ "${out}" == *DRY ]] && mix_job=DRY
    echo "mix: job ${mix_job}, spec ${spec}" | tee -a "${JOBS}"
fi

ntp_job=""; ema_job=""; ema_out_path=""
NTP_RUN="ntp-${ROUND}-train"
if stage_on ntp; then
    it="$(cat "${MODEL_MEGATRON}/latest_checkpointed_iteration.txt" 2>/dev/null | tr -d '[:space:]' || true)"
    it="${it:-${BASE_CKPT_ITER:-}}"
    out="$(RUN="${NTP_RUN}" BASE_CKPT_DIR="${MODEL_MEGATRON}" ${it:+BASE_CKPT_ITER="${it}"} SFT_DATA_ROOT="${MIX_NAME}" \
        PARTITION="${PART}" SBATCH_EXTRA="${QOS} ${mix_job:+--dependency=afterok:${mix_job/DRY/0}}" \
        run bash run.sh "${NTP_TASK}" 2>&1 | tee /dev/stderr)"
    ntp_job="$(echo "${out}" | grep -oE 'Submitted batch job [0-9]+' | grep -oE '[0-9]+' || true)"
    ema_job="$(echo "${out}" | grep -oE 'ema: job [0-9]+' | grep -oE '[0-9]+' || true)"
    ema_out_path="$(echo "${out}" | sed -nE 's/^ema: job [0-9]+.* -> ([^;]+); log .*/\1/p' | head -1 || true)"
    [[ "${out}" == *DRY ]] && ntp_job=DRY
    echo "ntp: job ${ntp_job}${ema_job:+, ema job ${ema_job}}, run ${NTP_RUN}" | tee -a "${JOBS}"
fi

if stage_on export; then
    ckpt="${SFT_OUT}/ckpts/${NTP_RUN}"
    if [[ -n "${ema_out_path}" ]]; then
        src="${ema_out_path}"
    else
        ea="${EMA_ALPHA:-$(yq r "${NTP_TASK}" ema.alpha 2>/dev/null || true)}"; [[ "${ea}" == null ]] && ea=""
        es="${EMA_START:-$(yq r "${NTP_TASK}" ema.start 2>/dev/null || true)}"; [[ "${es}" == null || -z "${es}" ]] && es="0"
        ee="${EMA_END:-$(yq r "${NTP_TASK}" ema.end 2>/dev/null || true)}"; [[ "${ee}" == null ]] && ee=""
        ek="${EMA_STRIDE:-$(yq r "${NTP_TASK}" ema.stride 2>/dev/null || true)}"; [[ "${ek}" == null || -z "${ek}" ]] && ek="1"
        es=$((10#${es}))
        ek=$((10#${ek}))
        [[ -z "${ee}" ]] || ee=$((10#${ee}))
        src="${ckpt}"
        if [[ -n "${EMA_OUT:-}" ]]; then
            src="${EMA_OUT}"
        elif [[ -n "${ea}" ]]; then
            src="${ckpt}-ema${ea}"
            (( es > 0 )) && src+="-s${es}"
            [[ -n "${ee}" ]] && src+="-to${ee}"
            (( ek > 1 )) && src+="-k${ek}"
            [[ "${EMA_FP32:-0}" == 1 ]] && src+="-fp32"
        fi
    fi
    # Export outside $SCRATCH/models/ so run.sh -> stage_model.sh never stages SRC onto itself.
    export_out="${SFT_OUT}/exports/minichonk-ntp-${ROUND}-hf"
    after="${ema_job:-${ntp_job}}"
    out="$(AFTER="${after/DRY/}" SRC="${src}" OUT="${export_out}" \
        run bash "${ROOT}/shared/sft-checkpoint/export_kda.sh" 2>&1 | tee /dev/stderr)"
    echo "export: job $(echo "${out}" | jobid || true) -> ${export_out}" | tee -a "${JOBS}"
    echo "next round: ROUND=<next> MODEL_HF=${export_out} MODEL_MEGATRON=${ckpt} bash $0" | tee -a "${JOBS}"
fi
