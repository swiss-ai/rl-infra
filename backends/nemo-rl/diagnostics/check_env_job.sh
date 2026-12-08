#!/bin/bash
# Submit check_env.sh as a one-node batch job in the Apertus 2 container, with the same site
# configuration and container setup launch.sh uses. Output goes to
# $OUT/slurm/<jobid>-check_env.out; the script prints the path and returns right away.
#   bash backends/nemo-rl/diagnostics/check_env_job.sh        (DRY_RUN=1 prints the sbatch command)
#   JOB_TIME, PARTITION, ACCOUNT and MODEL (passed on to check_env.sh) override the defaults.
#   CHECK_SCRIPT runs another script instead, as a path in the repository: backends/nemo-rl/setup/download_model.sh,
#   experts/chat/scripts/check_rubric_judge.sh, experts/stem/scripts/check_rg_verifier.sh.
#   JOB_NAME (default check_env) names the job and its log, $OUT/slurm/<jobid>-<JOB_NAME>.out.
#   CHECK_CPUS (default 64) sets the CPUs of the script: srun alone would give it one. A judge's first
#   start compiles kernels with one compiler per CPU and about 3 GB each, so not all 288.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
source "${ROOT}/sites/load.sh" && rl_infra_load
source "${ROOT}/backends/nemo-rl/config/container.sh"

case "${CONTAINER_RUNTIME}" in
    # The Container Engine reads the EDF when the job starts: one file per job, as launch.sh does.
    edf)   EDF="${OUT}/edf/${JOB_NAME:-check_env}-$(date +%Y%m%d-%H%M%S).toml"
           [[ "${DRY_RUN:-0}" == 1 ]] || { mkdir -p "${OUT}/edf" && container_render > "${EDF}"; }
           container_args="--environment=${EDF}" ;;
    pyxis) container_pyxis_env
           container_args="--container-image=${CONTAINER} --container-mounts=${MOUNTS} ${PYXIS_EXTRA_ARGS} --no-container-mount-home --container-workdir=/opt/nemo-rl" ;;
    *)     echo "ERROR: unknown CONTAINER_RUNTIME '${CONTAINER_RUNTIME}'" >&2; exit 1 ;;
esac
read -r -a extra <<< "${SBATCH_EXTRA}"
flags=(--nodes=1 --account="${ACCOUNT}" --partition="${PARTITION:-${DEFAULT_PARTITION}}" --time="${JOB_TIME:-00:30:00}"
       --job-name="${JOB_NAME:-check_env}" --output="${OUT}/slurm/%j-${JOB_NAME:-check_env}.out" ${extra[@]+"${extra[@]}"})
# A CHECK_SCRIPT with a / is a path in the repository (e.g. experts/stem/scripts/check_rg_verifier.sh).
script="${CHECK_SCRIPT:-check_env.sh}"; [[ "${script}" == */* ]] && script="${ROOT}/${script}" || script="${HERE}/${script}"
wrap="srun --ntasks=1 --cpus-per-task=${CHECK_CPUS:-64} ${container_args} bash ${script}"

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf 'sbatch'; printf ' %q' "${flags[@]}"; printf ' --wrap %q\n' "${wrap}"
    exit 0
fi
mkdir -p "${OUT}/slurm"
cd "${OUT}/slurm"   # submit from scratch (required on HANGANG)
submitted="$(sbatch "${flags[@]}" --wrap "${wrap}")"
echo "${submitted}"
echo "output: ${OUT}/slurm/${submitted##* }-${JOB_NAME:-check_env}.out"
