#!/bin/bash
# Non-intrusive hang diagnostics spawned by backends/megatron-sft/job/train.sbatch (HANG_CATCHER=1).
#   watch <job log> <out dir>        polls the job log for UCCL/DeepEP timeout lines, stalls
#                                    (CATCHER_STALL_S), or slow steps (CATCHER_SLOW_S).
#   dump <out dir> <round> <ranks>   runs per node via srun --overlap, sampling thread stats
#                                    and collecting py-spy / gdb backtraces for affected ranks.
# Every failure is ignored so training is never disturbed.
set -u

# --- Set diagnostic triggers and command defaults ---
PAT='wait_until_cmd_consumed|DeepEP timeout check failed'
MATCH=${CATCHER_MATCH:-pretrain_gpt.py}
GROUP=${CATCHER_EP_GROUP:-16}
STALL_S=${CATCHER_STALL_S:-0}
SLOW_S=${CATCHER_SLOW_S:-0}
SLOW_MAX=${CATCHER_SLOW_MAX:-3}
PYSPY=${CATCHER_PYSPY:-$(command -v py-spy 2>/dev/null)}
SELF=$(readlink -f "${BASH_SOURCE[0]}")

# --- Extract rank IDs and missing expert-group members ---
ranks_in() {   # Up to $1 distinct task IDs from srun -l output.
    sed -n -E 's/^ *([0-9]+): .*/\1/p' | awk -v n="$1" '!seen[$1]++ { print; if (++k >= n) exit }' | tr '\n' ' '
}

missing_in_groups() {   # $1 waiters, $2 timed-out ranks -> absent ranks in their groups.
    awk -v w="$1" -v d="$2" -v g="$GROUP" 'BEGIN {
        n = split(w, a, " "); for (i = 1; i <= n; i++) { seen[a[i]] = 1; grp[int(a[i] / g) * g] = 1 }
        m = split(d, b, " "); for (i = 1; i <= m; i++) seen[b[i]] = 1
        for (s in grp) for (r = s; r < s + g; r++) if (!(r in seen)) printf "%d ", r
    }'
}

# --- Run one distributed diagnostic round ---
run_round() {   # $1 output dir, $2 round, $3 ranks or ALL (py-spy only).
    echo "$(date '+%F %T') round $2: ranks [$3]" >>"$1/catcher.log"
    if [ "${CATCHER_DRY:-0}" = 1 ]; then
        bash "$SELF" dump "$1" "$2" "$3" >>"$1/catcher.log" 2>&1
    else
        timeout 300 srun --overlap --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
            --cpus-per-task=8 --network=disable_rdzv_get --kill-on-bad-exit=0 --job-name=hang-catcher \
            bash "$SELF" dump "$1" "$2" "$3" >>"$1/catcher.log" 2>&1
    fi
    echo "$(date '+%F %T') round $2 done (rc $?)" >>"$1/catcher.log"
}

# --- Watch the job log for hangs and slow steps ---
watch() {   # $1 log, $2 out
    local log=$1 out=$2 off=0 size new round=0 t1=0 ranks deepep wait miss started=0 last=0 iters=0 slow=0 armed=0
    trap 'kill $(jobs -p) 2>/dev/null; exit 0' TERM INT
    while sleep "${CATCHER_POLL:-15}"; do
        size=$(stat -c %s "$log" 2>/dev/null) || continue
        chunk=""
        if [ "$size" -gt "$off" ]; then
            chunk=$(tail -c +$(( off + 1 )) "$log" | head -c $(( size - off )))
            off=$size
        fi
        new=$(grep -a -E "$PAT" <<<"$chunk")
        if grep -a -q -E 'iteration +[0-9]+/|^ *[0-9]+: training \.\.\.' <<<"$chunk"; then started=1; last=$(date +%s); armed=1; fi
        iters=$(( iters + $(grep -a -c -E 'iteration +[0-9]+/' <<<"$chunk") ))
        if [ "$round" = 0 ] && [ "$SLOW_S" -gt 0 ] && [ "$iters" -ge 3 ] && [ "$armed" = 1 ] && [ "$slow" -lt "$SLOW_MAX" ] \
            && [ $(( $(date +%s) - last )) -ge "$SLOW_S" ]; then
            mkdir -p "$out" || exit 0
            slow=$(( slow + 1 )); armed=0
            echo "$(date '+%F %T') slow step after iteration $iters: no new iteration line for ${SLOW_S}s" >>"$out/catcher.log"
            run_round "$out" "slow$slow-it$iters" ALL
            continue
        fi
        if [ "$round" = 0 ] && [ -n "$new" ]; then
            mkdir -p "$out" || exit 0
            { echo "$(date '+%F %T') triggered by:"; head -20 <<<"$new"; } >>"$out/catcher.log"
            sleep 20
            wait=$(grep -a wait_until_cmd_consumed "$log" | ranks_in 100000)
            deepep=$(grep -a 'DeepEP timeout' "$log" | ranks_in 100000)
            miss=$(missing_in_groups "$wait" "$deepep")
            { echo "$(date '+%F %T') waiting ranks: [$wait]"; echo "timed-out ranks: [$deepep]";
              echo "MISSING from their expert group: [$miss]"; } >>"$out/catcher.log"
            ranks="$(echo "$deepep" | cut -d' ' -f1-4) $(echo "$wait" | cut -d' ' -f1-2) $miss"
            round=1; t1=$(date +%s)
            run_round "$out" 1 "$ranks"
        elif [ "$round" = 1 ]; then
            deepep=$(grep -a 'DeepEP timeout' <<<"$new" | ranks_in 4)
            if [ -n "$deepep" ] || [ $(( $(date +%s) - t1 )) -ge 180 ]; then
                { echo "$(date '+%F %T') round 2 lines:"; grep -a 'DeepEP timeout' <<<"$new" | head -8; } >>"$out/catcher.log"
                run_round "$out" 2 "$deepep $miss"
                exit 0
            fi
        elif [ "$round" = 0 ] && [ "$STALL_S" -gt 0 ] && [ "$started" = 1 ] && [ $(( $(date +%s) - last )) -ge "$STALL_S" ]; then
            mkdir -p "$out" || exit 0
            echo "$(date '+%F %T') stall trigger: no new iteration line for ${STALL_S}s" >>"$out/catcher.log"
            round=2
            run_round "$out" stall ALL
            exit 0
        fi
    done
}

# --- Sample per-thread process state ---
sample() {   # Emit per-thread state, CPU, wait-channel, and syscall fields.
    for t in /proc/"$1"/task/*; do echo "${t##*/}"; done | awk -v p="$1" '{
        d = "/proc/" p "/task/" $1
        s = ""; getline s < (d "/stat"); close(d "/stat")
        i = 0; for (j = 1; j <= length(s); j++) if (substr(s, j, 1) == ")") i = j
        n = split(substr(s, i + 2), f, " ")
        c = ""; getline c < (d "/comm"); close(d "/comm"); gsub(/ /, "_", c)
        w = ""; getline w < (d "/wchan"); close(d "/wchan"); if (w == "" || w == "0") w = "-"
        sc = ""; getline sc < (d "/syscall"); close(d "/syscall"); split(sc, a, " "); sc = (a[1] == "" ? "-" : a[1])
        nv = 0; while ((getline l < (d "/status")) > 0) if (l ~ /^nonvoluntary_ctxt_switches/) { split(l, b, /[ \t]+/); nv = b[2] }
        close(d "/status")
        print $1, f[1], f[12], f[13], f[37], nv, w, sc, c
    }'
}

# --- Find the top-level Megatron training processes ---
training_pids() {   # Exclude child processes such as dataloader workers.
    local d p pp exe
    for d in /proc/[0-9]*; do
        p=${d#/proc/}
        [ -O "$d" ] || continue
        grep -qa -- "$MATCH" "$d/cmdline" 2>/dev/null || continue
        exe=$(readlink "$d/exe" 2>/dev/null); case "${exe##*/}" in python*) ;; *) continue ;; esac
        pp=$(awk '/^PPid:/ { print $2 }' "$d/status" 2>/dev/null)
        grep -qa -- "$MATCH" "/proc/$pp/cmdline" 2>/dev/null && case "$(readlink "/proc/$pp/exe" 2>/dev/null)" in */python*) continue ;; esac
        echo "$p"
    done
}

# --- Collect per-rank process and stack diagnostics ---
dump() {
    local out=$1 round=$2 want=" $3 " host pids p rank tmp gdbit=0 spyit=0
    host=$(hostname -s); tmp=$(mktemp -d -p /tmp) || exit 0
    exec >"$out/round$round-$host.txt" 2>&1
    echo "# $(date '+%F %T.%N') $host round $round, ranks named: [${3}] | loadavg $(cat /proc/loadavg)"
    pids=$(training_pids)
    for p in $pids; do
        rank=$(tr '\0' '\n' <"/proc/$p/environ" 2>/dev/null | sed -n 's/^SLURM_PROCID=//p')
        echo "$p ${rank:-?}" >>"$tmp/ranks"
        case "$want" in *" ALL "*) spyit=1 ;; *" ${rank:-x} "*) gdbit=1; spyit=1 ;; esac
        sample "$p" >"$tmp/a.$p"
    done
    sleep 5
    for p in $pids; do sample "$p" >"$tmp/b.$p"; done
    for p in $pids; do
        rank=$(awk -v p="$p" '$1 == p { print $2 }' "$tmp/ranks")
        echo
        echo "## rank $rank pid $p | $(grep -h -E '^(Threads|Cpus_allowed_list):' "/proc/$p/status" 2>/dev/null | tr -s '\t\n' '  ')"
        echo "tid state(t0/t5) cpu_ticks_in_5s(user+sys,100/s) last_cpu invol_switches_in_5s wchan syscall comm"
        awk 'NR == FNR { a[$1] = $0; next } ($1 in a) { split(a[$1], x, " ");
             print $1, x[2] "/" $2, ($3 - x[3]) + ($4 - x[4]), $5, $6 - x[6], $7, $8, $9 }' \
            "$tmp/a.$p" "$tmp/b.$p" | sort -k3,3nr
    done
    # Read the container cache through the first training process's /proc root.
    p=$(printf '%s\n' "$pids" | head -1); tc=
    [ -n "$p" ] && tc=/proc/$p/root$(tr '\0' '\n' <"/proc/$p/environ" 2>/dev/null | sed -n 's/^TRITON_CACHE_DIR=//p')
    if [ -n "$p" ] && [ -f "$tc/.triton_warm_done" ]; then
        echo
        echo "## triton entries compiled during the job on $host (newer than the seed stamp $(date -r "$tc/.triton_warm_done" '+%T'))"
        find "$tc" -mindepth 2 -maxdepth 2 -name '*.json' -newer "$tc/.triton_warm_done" -printf '%TT %f\n' 2>/dev/null | sort | head -60
        echo "(entries: $(find "$tc" -mindepth 1 -maxdepth 1 -newer "$tc/.triton_warm_done" 2>/dev/null | wc -l))"
    fi
    if [ "$spyit" = 1 ] && [ -x "$PYSPY" ]; then
        for p in $pids; do
            ( timeout 90 "$PYSPY" dump --native --subprocesses --pid "$p" >"$tmp/s.$p" 2>&1 \
                || { echo "(py-spy --native failed, retrying without)"; timeout 60 "$PYSPY" dump --subprocesses --pid "$p"; } >>"$tmp/s.$p" 2>&1 ) &
        done
        wait
        for p in $pids; do echo; echo "## py-spy pid $p (rank $(awk -v p="$p" '$1 == p { print $2 }' "$tmp/ranks"))"; cat "$tmp/s.$p"; done
    fi
    if [ "$gdbit" = 1 ]; then
        command -v cxi_stat >/dev/null && { echo; echo "## cxi_stat"; timeout 20 cxi_stat 2>&1 | head -80; }
        for p in $pids; do
            if command -v gdb >/dev/null; then
                timeout 150 gdb -p "$p" -batch -nx -iex 'set debuginfod enabled off' -ex 'set pagination off' \
                    -ex 'info threads' -ex 'thread apply all bt 30' >"$tmp/g.$p" 2>&1 &
            else
                timeout 150 eu-stack -p "$p" >"$tmp/g.$p" 2>&1 &
            fi
        done
        wait
        for p in $pids; do echo; echo "## backtraces pid $p (rank $(awk -v p="$p" '$1 == p { print $2 }' "$tmp/ranks"))"; cat "$tmp/g.$p"; done
    fi
    echo "# done $(date '+%F %T.%N')"
    rm -rf "$tmp"
}

# --- Dispatch the requested watcher or dump mode ---
case "${1:-}" in
    watch) watch "$2" "$3" ;;
    dump) dump "$2" "$3" "${4:-}" ;;
    *) echo "usage: bash hang-catcher.sh watch <job log> <out dir> | dump <out dir> <round> <ranks>"; exit 1 ;;
esac
