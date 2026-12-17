#!/bin/bash
# gpu_util.sh — GPU-utilisation instrumentation and accounting.
#
# IT monitors GPU utilisation and deprioritises users whose jobs sit idle on
# allocated cards (pythia/README.md, pythia/notes.md). This library makes that
# measurable rather than hoped-for:
#
#   util_start      begin sampling; call it as the FIRST line after allocation
#   phase NAME      stamp a phase transition
#   util_report     print mean/median util overall and per phase
#   util_wait PIDS  wait on jobs WITHOUT hanging on the sampler (see below)
#   util_guard      warn loudly if mean util is under a threshold
#
# Generalised from the market-jepa pattern in
# reference/slurm_probe_breadth.sh. Two things there are worth restating
# because both were learned the expensive way:
#
# 1. A JOB HOLDS ITS GPU FROM ALLOCATION, NOT FROM THE FIRST KERNEL. Venv
#    builds, data staging, checkpoint rsync and imports are all GPU time bought
#    and not used, and they are what drags a job's average down. Sampling has to
#    start before any of that, which is why util_start belongs on the first line.
#
# 2. NEVER CALL BARE `wait` WITH THE SAMPLER RUNNING. `nvidia-smi -l 2` never
#    exits, so it is a background child that bare `wait` blocks on forever: the
#    real work finishes, the shell sits in wait4 holding idle GPUs, and nothing
#    downstream runs. In market-jepa that cost one wave its entire 12-hour
#    allocation with every result already on disk. Use util_wait, which waits on
#    explicit PIDs only.
#
# Usage:
#   source "${PYTHIA_DIR}/lib/gpu_util.sh"
#   util_start "${LOG_DIR}"
#   phase rollout
#   big_thing & util_wait $!
#   util_report; util_guard 60

UTIL_SAMPLE_INTERVAL="${UTIL_SAMPLE_INTERVAL:-2}"
UTIL_SAMPLER_PID=""
UTIL_LOG_DIR=""
UTIL_GPU_CSV=""
UTIL_PHASE_TSV=""

util_start() {
    UTIL_LOG_DIR="${1:?util_start needs a log directory}"
    mkdir -p "${UTIL_LOG_DIR}"
    UTIL_GPU_CSV="${UTIL_LOG_DIR}/gpu_util.csv"
    UTIL_PHASE_TSV="${UTIL_LOG_DIR}/phases.tsv"
    : > "${UTIL_PHASE_TSV}"

    # nvidia-smi's own polling loop: no ssh round trip, no python, one row per
    # GPU per interval. Written unbuffered so a killed job still leaves a
    # readable trace.
    nvidia-smi \
        --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
        --format=csv,noheader,nounits -l "${UTIL_SAMPLE_INTERVAL}" \
        > "${UTIL_GPU_CSV}" 2>/dev/null &
    UTIL_SAMPLER_PID=$!

    # Stop the sampler on every exit path, or it outlives the job and the next
    # job on this node inherits a stray nvidia-smi.
    #
    # pt_on_exit, NOT `trap ... EXIT`. A bare trap REPLACES whatever was
    # registered before it, and this line used to throw away the archive
    # traps of every script that set one before calling util_start --
    # slurm_continued_rl.sh among them, which is the 125-GPU-hour job. The
    # jobs completed with exit 0 and pushed nothing. See the note above
    # pt_on_exit in paths.sh.
    if declare -F pt_on_exit >/dev/null 2>&1; then
        pt_on_exit util_stop
    else
        # gpu_util.sh sourced without paths.sh. Every script in pythia/
        # sources both, so this is a safety net rather than a path anyone
        # takes -- but a sampler that is never stopped outlives the job.
        echo "  WARNING: paths.sh not sourced; util_stop uses a bare trap" \
             "and will REPLACE any EXIT trap set before now" >&2
        trap 'util_stop' EXIT INT TERM
    fi
    phase alloc
}

util_stop() {
    [ -n "${UTIL_SAMPLER_PID}" ] || return 0
    kill "${UTIL_SAMPLER_PID}" 2>/dev/null || true
    wait "${UTIL_SAMPLER_PID}" 2>/dev/null || true
    UTIL_SAMPLER_PID=""
}

phase() {
    local name="${1:?phase needs a name}"
    [ -n "${UTIL_PHASE_TSV}" ] || return 0
    printf '%s\t%s\t%s\n' "$(date +%s)" "$(date +%H:%M:%S)" "${name}" >> "${UTIL_PHASE_TSV}"
    echo "==> PHASE ${name} at $(date +%H:%M:%S)"
}

# Wait on explicit PIDs. See hazard (2) in the header: this is the whole point.
# A trap firing during `wait` makes bash return 128+signo and ABANDON the
# wait, even though the child is still running. With --signal=B:USR1@900 that
# happens fifteen minutes before every wall, so a job whose USR1 handler does
# not requeue exits 138 with its training process alive -- losing the final
# validation and checkpoint it was about to write.
#
# Jobs 263979 and 263980 did exactly that: both reached step 32 of 63, both
# recorded FAILED at 5h45m against a 6h wall, both at 94% GPU utilisation with
# nothing wrong. The requeue fix that stopped an infinite retry loop had
# converted it into dying a quarter of an hour early.
#
# So: resume the wait while the child is still there. A status above 128 with a
# live PID is a trap, not a death; a status above 128 with a dead PID is a real
# signal kill and is returned as such.
util_wait() {
    [ $# -gt 0 ] || return 0
    local pid rc=0 st
    for pid in "$@"; do
        while true; do
            wait "${pid}" && { st=0; } || st=$?
            # A terminating signal delivered to US must not be swallowed. The
            # resume below exists for a signal that interrupted `wait` while a
            # healthy child kept working; scancel instead TERMs the whole
            # cgroup, so `wait` reports the CHILD's death-by-signal and the
            # `kill -0` guard sees a multi-rank teardown still in progress and
            # resumes anyway. Job 280257 did exactly that and left its
            # checkpoints unpushed. A trap that sets UTIL_TERMINATING breaks
            # the tie in the only direction that is ever right.
            if [ "${UTIL_TERMINATING:-0}" = 1 ]; then
                echo "  [util_wait] terminating; declining to wait on" \
                     "${pid}" >&2
                break
            fi
            if [ "${st}" -gt 128 ] && kill -0 "${pid}" 2>/dev/null; then
                _util_resumes=$(( ${_util_resumes:-0} + 1 ))
                if [ "${_util_resumes}" -gt 3 ]; then
                    echo "  [util_wait] signal ${st} during wait, ${pid} still" \
                         "up after ${_util_resumes} resumes; giving up" >&2
                    break
                fi
                echo "  [util_wait] signal ${st} during wait; ${pid} still" \
                     "running, resuming (${_util_resumes})" >&2
                continue
            fi
            break
        done
        [ "${st}" -eq 0 ] || rc="${st}"
    done
    return "${rc}"
}

# Mean utilisation over the whole allocation, and per phase. The overall number
# is the one IT sees, so it is printed first and unqualified.
util_report() {
    [ -s "${UTIL_GPU_CSV}" ] || { echo "==> no GPU samples collected"; return 0; }

    echo ""
    echo "──────────────── GPU utilisation ────────────────"
    awk -F', *' '
        { n++; sum += $3; if ($3 >= 90) hi++; if ($3 <= 5) lo++;
          mem += $5; pw += $6 }
        END {
            if (!n) { print "  no samples"; exit }
            printf "  samples      %d (every %s s, all GPUs)\n", n, interval
            printf "  mean util    %.1f%%\n", sum / n
            printf "  >=90%% util   %.1f%% of samples\n", 100 * hi / n
            printf "  <=5%% util    %.1f%% of samples   <-- this is what gets noticed\n", 100 * lo / n
            printf "  mean mem     %.0f MiB\n", mem / n
            printf "  mean power   %.0f W\n", pw / n
        }' interval="${UTIL_SAMPLE_INTERVAL}" "${UTIL_GPU_CSV}"

    [ -s "${UTIL_PHASE_TSV}" ] || { echo "─────────────────────────────────────────────────"; return 0; }

    echo ""
    echo "  per phase (wall seconds, mean util):"
    # Phases are start-stamps; a phase runs until the next stamp, and the last
    # one runs until now. Both files are read by ONE awk, so they must share a
    # field separator -- the ranges file is written comma-separated for that
    # reason. (Writing it tab-separated and reading with -F', *' silently gave
    # every phase an empty name and a nonsense duration.)
    awk -F'\t' -v now="$(date +%s)" '
        { t[NR] = $1; n[NR] = $3 }
        END {
            for (i = 1; i <= NR; i++)
                printf "%s,%s,%s\n", t[i], (i < NR ? t[i+1] : now), n[i]
        }' "${UTIL_PHASE_TSV}" > "${UTIL_LOG_DIR}/.phase_ranges"

    awk -F', *' '
        NR == FNR { lo[FNR] = $1 + 0; hi[FNR] = $2 + 0; nm[FNR] = $3; np = FNR; next }
        {
            # nvidia-smi timestamp: YYYY/MM/DD HH:MM:SS.mmm -> epoch
            ts = $1; gsub(/\//, " ", ts); gsub(/[:.]/, " ", ts)
            split(ts, p, " ")
            e = mktime(p[1] " " p[2] " " p[3] " " p[4] " " p[5] " " p[6])
            for (i = 1; i <= np; i++)
                if (e >= lo[i] && e <= hi[i]) { s[i] += $3; c[i]++; break }
        }
        END {
            for (i = 1; i <= np; i++) {
                dur = hi[i] - lo[i]
                if (c[i]) printf "    %-18s %6ds  %5.1f%%\n", nm[i], dur, s[i] / c[i]
                else      printf "    %-18s %6ds      -  (no samples)\n", nm[i], dur
            }
        }' "${UTIL_LOG_DIR}/.phase_ranges" "${UTIL_GPU_CSV}"
    rm -f "${UTIL_LOG_DIR}/.phase_ranges"
    echo "─────────────────────────────────────────────────"
}

# Non-fatal by design: a job that already did its work should not be failed for
# a utilisation number. But say it loudly, because the alternative is finding
# out from IT.
util_guard() {
    local threshold="${1:-60}"
    [ -s "${UTIL_GPU_CSV}" ] || return 0
    local mean
    mean=$(awk -F', *' '{ s += $3; n++ } END { printf "%.0f", (n ? s / n : 0) }' "${UTIL_GPU_CSV}")
    if [ "${mean}" -lt "${threshold}" ]; then
        echo ""
        echo "########################################################"
        echo "# LOW GPU UTILISATION: ${mean}% mean, threshold ${threshold}%"
        echo "#"
        echo "# IT deprioritises users whose jobs idle on allocated"
        echo "# cards. Before resubmitting, read the per-phase table"
        echo "# above and move the offending phase off the GPU:"
        echo "#   - venv build / data staging  -> pythia/slurm_cpu_prep.sh"
        echo "#   - judge generation stalls    -> async reward overlap"
        echo "#   - optimizer-offload stalls   -> OFFLOAD=0 on H200"
        echo "#   - checkpoint saves           -> raise save_freq"
        echo "########################################################"
        return 1
    fi
    echo "==> GPU utilisation OK: ${mean}% mean (threshold ${threshold}%)"
    return 0
}
