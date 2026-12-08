#!/bin/bash
# Batch script of a Lean training job with its Kimina server inside the job (run.sh here sets BATCH_SCRIPT, and
# backends/nemo-rl/launch.sh submits it in place of ray.sub). It runs on the job's first node, the Ray head:
#   1. starts server_job.sh, in the background, outside the container (as the sampler runs Kimina next to vLLM), on
#      the node KIMINA_NODE names; the training reads its address and key at job start through endpoint.sh, as
#      before;
#   2. runs NeMo-RL's ray.sub (RAY_SUB) unchanged, and ends with its exit status;
#   3. restarts a server that dies, up to KIMINA_RESTARTS times, under the same address and key; when none is
#      left it cancels the job, which is worth nothing without its verifier;
#   4. cancels the job if the Ray head is not up KIMINA_HEAD_LIMIT seconds after the job started (in run 3949635
#      the head's container never started, and ray.sub waits for it without a limit).
# The server's memory stays on the Grace CPUs' NUMA nodes (KIMINA_MEMBIND), off the GPUs' memory, and it runs
# at a lower CPU priority than the training. It is small: in run 3948553 the first node, a trainer and the
# training's Ray head, bottomed out at 80 GB free of the job's 450 GB per node (trainer nodes at 104-142 GB, vLLM
# nodes above 350 GB). A warm REPL holds about 2.2 GB at peak and the Lean
# copy in /dev/shm 9 GB, so 16 REPLs (KIMINA_REPLS) take about 44 GB. A requeued job starts all of this again.
# Each action is logged with "[kimina ...]" in the job's output.
# The #SBATCH lines are ray.sub's; launch.sh gives the rest on the command line.
#SBATCH --exclusive
#SBATCH --dependency=singleton
set -uo pipefail
: "${RAY_SUB:?}" "${KIMINA_DIR:?}" "${KIMINA_RL_INFRA:?}" "${KIMINA_ENDPOINT_FILE:?}" "${KIMINA_HEADER_ROWS:?}"
REPLS="${KIMINA_REPLS:-16}"
RESTARTS="${KIMINA_RESTARTS:-3}"
HEAD_LIMIT="${KIMINA_HEAD_LIMIT:-600}"
MEMBIND="${KIMINA_MEMBIND-0-3}"
NUM_SERVERS="${KIMINA_SERVERS:-1}"
HEAD_NODE="$(hostname -s)"
mapfile -t ALL_NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
TOTAL_NODES="${#ALL_NODES[@]}"

# Pick Kimina host node(s). In multi-server mode (KIMINA_SERVERS > 1), spread servers across
# the last K non-head nodes and export KIMINA_EXCLUDE_TRAIN_NODES so ray.sub omits "off_head"
# on those nodes, guaranteeing env.train_off_head: true places only vLLM (312-359 GiB free
# host RAM) on them and never CPU-offloaded Megatron trainers.
SERVER_NODES=()
if (( NUM_SERVERS > 1 && TOTAL_NODES > 1 )); then
    # Preserve at least KIMINA_MIN_TRAIN_NODES (default 8 for Chonk) off_head nodes + 1 head node.
    min_train="${KIMINA_MIN_TRAIN_NODES:-8}"
    max_k=$(( TOTAL_NODES - min_train - 1 ))
    if (( max_k < 1 )); then max_k=1; fi
    if (( NUM_SERVERS > max_k )); then NUM_SERVERS="${max_k}"; fi
    start_idx=$(( TOTAL_NODES - NUM_SERVERS ))
    for (( i = start_idx; i < TOTAL_NODES; i++ )); do
        [[ "${ALL_NODES[i]}" != "${HEAD_NODE}" ]] && SERVER_NODES+=("${ALL_NODES[i]}")
    done
    (( ${#SERVER_NODES[@]} == 0 )) && SERVER_NODES=("${HEAD_NODE}")
else
    case "${KIMINA_NODE:-last}" in
        first) SERVER_NODES=("${HEAD_NODE}") ;;
        last)  SERVER_NODES=("${ALL_NODES[$(( TOTAL_NODES - 1 ))]}") ;;
        *)     IFS=',' read -r -a SERVER_NODES <<< "${KIMINA_NODE}" ;;
    esac
fi

# Exclude non-head Kimina nodes from Megatron's "off_head" pool whenever enough off_head nodes remain.
exclude_nodes=()
for n in "${SERVER_NODES[@]}"; do
    [[ "${n}" != "${HEAD_NODE}" ]] && exclude_nodes+=("${n}")
done
if (( ${#exclude_nodes[@]} > 0 && TOTAL_NODES - 1 - ${#exclude_nodes[@]} >= ${KIMINA_MIN_TRAIN_NODES:-8} )); then
    KIMINA_EXCLUDE_TRAIN_NODES="$(IFS=','; echo "${exclude_nodes[*]}")"
    export KIMINA_EXCLUDE_TRAIN_NODES
fi

LOGS="$(dirname "${KIMINA_ENDPOINT_FILE}")/logs"
# ray.sub's own log folder, where it writes STARTED_RAY_HEAD.
if [[ -n "${SLURM_RESTART_COUNT:-}" ]]; then
    RAY_LOGS="${BASE_LOG_DIR:-${SLURM_SUBMIT_DIR}}/${SLURM_JOB_ID}-${SLURM_RESTART_COUNT}-logs"
else
    RAY_LOGS="${BASE_LOG_DIR:-${SLURM_SUBMIT_DIR}}/${SLURM_JOB_ID}-logs"
fi
TAG="${SLURM_JOB_ID}-r${SLURM_RESTART_COUNT:-0}"
mkdir -p "${LOGS}"
say() { echo "[kimina $(date '+%F %T')] $*"; }

# numactl --interleave spreads REPL host RAM evenly across CPU NUMA nodes 0-3, off GPU HBM.
membind=()
if [[ -n "${MEMBIND}" ]] && command -v numactl > /dev/null; then
    if numactl --interleave="${MEMBIND}" true 2> /dev/null; then
        membind=(numactl --interleave="${MEMBIND}")
    elif numactl --membind="${MEMBIND}" true 2> /dev/null; then
        membind=(numactl --membind="${MEMBIND}")
    fi
fi

# One shared API key across all servers in this job (mode 600).
SHARED_KEY="$(head -c 24 /dev/urandom | base64 | tr -d '/+=')"
mkdir -p "$(dirname "${KIMINA_ENDPOINT_FILE}")"
rm -f "${KIMINA_ENDPOINT_FILE}" "${KIMINA_ENDPOINT_FILE}.key" "${KIMINA_ENDPOINT_FILE}".[0-9]*
(umask 077 && : > "${KIMINA_ENDPOINT_FILE}.key" && chmod 600 "${KIMINA_ENDPOINT_FILE}.key")
echo "${SHARED_KEY}" > "${KIMINA_ENDPOINT_FILE}.key"
for idx in "${!SERVER_NODES[@]}"; do
    ef="${KIMINA_ENDPOINT_FILE}.${idx}"
    (umask 077 && : > "${ef}.key" && chmod 600 "${ef}.key")
    echo "${SHARED_KEY}" > "${ef}.key"
done

say "topology: ${#SERVER_NODES[@]} server(s) on [${SERVER_NODES[*]}], ${REPLS} REPLs/server (total $(( ${#SERVER_NODES[@]} * REPLS ))); exclude_train=[${KIMINA_EXCLUDE_TRAIN_NODES:-none}]"

# Each server instance runs its own restart loop on its assigned vLLM node.
serve_one() {
    local idx=$1 node=$2 ef="${KIMINA_ENDPOINT_FILE}.$1" n=0 rc
    local step=()
    if [[ "${node}" != "${HEAD_NODE}" ]]; then
        step=(srun --overlap --nodes=1 --ntasks=1 --nodelist="${node}" --gres=none --cpu-bind=none
              --kill-on-bad-exit=0 -p "${SLURM_JOB_PARTITION}" -A "${SLURM_JOB_ACCOUNT}")
        until [[ -f "${RAY_LOGS}/STARTED_RAY_HEAD" ]]; do sleep 10; done
    fi
    while true; do
        # Restore per-server key file before every start (server_job.sh deletes it early on line 25).
        (umask 077 && : > "${ef}.key" && chmod 600 "${ef}.key")
        echo "${SHARED_KEY}" > "${ef}.key"
        say "server[${idx}] start ${n} on ${node}:${KIMINA_PORT:-1120}, ${REPLS} REPLs, log ${LOGS}/${TAG}-kimina-${idx}-${n}.out"
        env LEAN_KIMINA_DIR="${KIMINA_DIR}" ROOT="${KIMINA_RL_INFRA}" ENDPOINT_FILE="${ef}" \
            MAX_REPLS="${REPLS}" PORT="${KIMINA_PORT:-1120}" HEADER_ROWS="${KIMINA_HEADER_ROWS}" KEEP_KEY=1 \
            SERVER_LOG="${LOGS}/${TAG}-server-${idx}-${n}.log" \
            ${step[@]+"${step[@]}"} ${membind[@]+"${membind[@]}"} nice -n "${KIMINA_NICE:-5}" bash "${KIMINA_DIR}/server_job.sh" \
            > "${LOGS}/${TAG}-kimina-${idx}-${n}.out" 2>&1 &
        wait $!; rc=$?
        n=$((n + 1))
        if (( n > RESTARTS )); then
            say "server[${idx}] on ${node} ended (exit ${rc}) and no restart is left"
            return "${rc}"
        fi
        say "server[${idx}] on ${node} ended (exit ${rc}); restart ${n} of ${RESTARTS} in 10 s"
        sleep 10
    done
}

# Publish comma-separated URLs to KIMINA_ENDPOINT_FILE once all K servers pass controls.
publish_endpoints() {
    local k="${#SERVER_NODES[@]}" urls=() i ef
    while true; do
        urls=()
        for (( i = 0; i < k; i++ )); do
            ef="${KIMINA_ENDPOINT_FILE}.${i}"
            [[ -s "${ef}" ]] && urls+=("$(< "${ef}")")
        done
        if (( ${#urls[@]} == k )); then
            local joined
            joined="$(IFS=','; echo "${urls[*]}")"
            printf '%s\n' "${joined}" > "${KIMINA_ENDPOINT_FILE}.part"
            mv -f "${KIMINA_ENDPOINT_FILE}.part" "${KIMINA_ENDPOINT_FILE}"
            say "all ${k} Kimina server(s) ready: ${joined}"
            return 0
        fi
        sleep 3
    done
}

# Supervise all server loops; only cancel the job if ALL servers die permanently.
serve() {
    local pids=() idx failed=0
    publish_endpoints &
    local pub_pid=$!
    for idx in "${!SERVER_NODES[@]}"; do
        serve_one "${idx}" "${SERVER_NODES[idx]}" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        wait "${pid}" || failed=$((failed + 1))
    done
    kill "${pub_pid}" 2>/dev/null || true
    if (( failed >= ${#SERVER_NODES[@]} )); then
        say "all ${#SERVER_NODES[@]} Kimina server(s) exhausted restarts: cancelling job ${SLURM_JOB_ID}"
        scancel "${SLURM_JOB_ID}"
        return 1
    fi
}

# The Ray head check.
watch_head() {
    local t=0
    while (( t < HEAD_LIMIT )); do
        [[ -f "${RAY_LOGS}/STARTED_RAY_HEAD" ]] && { say "the Ray head is up after ${t} s"; return 0; }
        sleep 10; t=$((t + 10))
    done
    [[ -f "${RAY_LOGS}/STARTED_RAY_HEAD" ]] && return 0
    say "no Ray head (${RAY_LOGS}/STARTED_RAY_HEAD) ${HEAD_LIMIT} s after the start: cancelling job ${SLURM_JOB_ID}"
    scancel "${SLURM_JOB_ID}"
}

# Process groups of their own, so stopping them also stops the server's REPLs and the sleeps.
set -m
serve & SERVE_PID=$!
watch_head & WATCH_PID=$!
set +m
stop() {
    kill -TERM -- "-${WATCH_PID}" 2> /dev/null
    kill -TERM -- "-${SERVE_PID}" 2> /dev/null
    wait "${SERVE_PID}" 2> /dev/null
}
RAY_PID=""
trap 'say "signal: stopping"; [[ -n "${RAY_PID}" ]] && kill -TERM "${RAY_PID}" 2> /dev/null; stop; wait 2> /dev/null; exit 143' TERM INT

# The job's real end: with --time-min Slurm sets the time limit only when the job starts, and a requeued job
# gets a new one. driver_retry.sh saves the last checkpoint NRL_SAVE_MARGIN_S before it (ray.sub passes the
# environment into the container).
end=$(SLURM_TIME_FORMAT=%s squeue -h -j "${SLURM_JOB_ID}" -o %e 2> /dev/null | head -n 1)
if [[ "${end}" =~ ^[0-9]+$ ]]; then
    export NRL_JOB_END_EPOCH="${end}"
    say "the job ends $(date -d "@${end}" '+%F %T') ($(( (end - $(date +%s)) / 60 )) min from now)"
else
    say "could not read the job's end time (squeue: '${end}'); the save deadline set at submission stays"
fi

# No core files from the job's processes (NRL_CORE_LIMIT, default 0; srun passes the limit on). Clariden's
# core_pattern is core_%h_%p, relative, and the processes run in the NeMo-RL clone in the home directory: J1 4008441's
# preemption on 2026-11-24 left 10 cores there (up to 14.7 GB each), and the home went over its 50 GB quota, which
# makes setup.sh fail. CUDA's GPU core dumps (CUDA_COREDUMP_FILE, in the log folder) are set separately.
ulimit -c "${NRL_CORE_LIMIT:-0}" 2> /dev/null || say "could not set the core file limit to ${NRL_CORE_LIMIT:-0}"

bash "${RAY_SUB}" &
RAY_PID=$!
wait "${RAY_PID}"; rc=$?
say "ray.sub ended with ${rc}: stopping the server"
stop
exit "${rc}"
