#!/bin/bash
# Build a trace dataset for NTP mixes (traces.py) in a one-node job: an RL run's rollouts from its per-step dump
# (train_data_step*.jsonl, written with env.train_dump_text_only: false), with the run's token ids and loss weights on
# the generated tokens, under ${NTP_DATA}/traces/<NAME>/.
#   NAME=r0-stem DUMP=<RL run's log folder> bash backends/megatron-sft/setup/traces.sh [traces.py options]
# e.g. `--min-reward 1.0 --max-per-prompt 2 --steps 50:100 --loss-weight 1.0` (traces.py --help); NTP_DATA (default
# ${SFT_OUT}/ntp), TRACE_PARTITION, TRACE_TIME. A mix takes the folder as a dataset `source`.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$(cd "${HERE}/.." && pwd)"
ROOT="$(cd "${BACKEND_DIR}/../.." && pwd)"
source "${ROOT}/sites/load.sh" && rl_infra_load
: "${NAME:?NAME=<dataset name>}"; : "${DUMP:?DUMP=<RL log folder with train_data_step*.jsonl>}"
NTP_DATA="${NTP_DATA:-${SFT_OUT}/ntp}"
OUT="${NTP_DATA}/traces"; mkdir -p "${OUT}" "${SFT_OUT}/logs"
read -r -a dumps <<< "${DUMP}"
# AFTER=<job id>: wait for the RL job, whose log folder may not exist yet.
[[ -n "${AFTER:-}" ]] || for d in "${dumps[@]}"; do [[ -d "${d}" ]] || { echo "ERROR: DUMP folder ${d} not found" >&2; exit 1; }; done
opts=""; [[ $# -eq 0 ]] || printf -v opts '%q ' "$@"
dump_args=""; printf -v dump_args '%q ' "${dumps[@]}"
echo "traces ${NAME}: ${DUMP} -> ${OUT}/${NAME} ${*}"
read -r -a extra <<< "${TRACE_SBATCH_EXTRA:-}"   # e.g. TRACE_PARTITION=highprio TRACE_SBATCH_EXTRA=--qos=highprio2
sbatch ${extra[@]+"${extra[@]}"} ${AFTER:+--dependency=afterany:${AFTER}} --nodes=1 --time="${TRACE_TIME:-01:00:00}" --account="${ACCOUNT}" --partition="${TRACE_PARTITION:-debug}" \
    --job-name="ntp-traces-${NAME}" --output="${SFT_OUT}/logs/%x-%j.out" --chdir="${SFT_OUT}/logs" <<SBATCH
#!/bin/bash
set -euo pipefail
srun --ntasks=1 --cpus-per-task=\${SLURM_CPUS_ON_NODE} --environment="${SFT_EDF}" python3 "${HERE}/traces.py" \
    --dump ${dump_args} --out "${OUT}" --name "${NAME}" ${opts}
SBATCH
