#!/bin/bash
# paths.sh — the two-tier storage model, and staging between the tiers.
#
# Measured on Pythia (probe job 254421, node pgpu021) rather than assumed:
#
#   $HOME                14 G total, 8 G free     too small for an 8B checkpoint
#   /project_gpfs/bll    150 T, 27 T free         root-owned, NOT writable
#   /hpc_temp            56 T, 53 T free          writable, the only big space
#   /tmp                 10 G                     node-local
#
# and /hpc_temp is mounted on COMPUTE NODES ONLY -- it does not exist on the
# login nodes. So:
#
#   DURABLE   bll01:/data/lab/prob_token    several TB, permanent. Reached from
#                                           Pythia over the reverse SSH that
#                                           pythia/notes.md describes (verified:
#                                           `ssh bll01` works from Pythia and
#                                           sees /data/lab/prob_token).
#   LAB       /hpc_temp/$USER/prob_token    fast NVMe working copy. **NODE-LOCAL**
#                                           and purged after 14 days.
#   REPO      $HOME/prob-token              code only; small and persistent.
#
# Big inputs are staged DURABLE -> LAB at job start; results are pushed back
# LAB -> DURABLE at job end, because nothing on /hpc_temp survives the
# fortnight.
#
# ── THE EVICTION TRAP, inherited from reference/stage_data.sh ────────────────
#
# /hpc_temp evicts by MODTIME, and `rsync -a` PRESERVES SOURCE MTIMES. So data
# staged from bll01 whose files were written weeks ago looks weeks old and can
# be evicted the same night it was staged. In the market-jepa project this
# killed 5 of 10 months mid-job at ~02:00. Everything staged is therefore
# touched afterwards, and touched again on every already-staged skip, so data
# in active use always looks fresh to the cleaner.
#
# That matters more here than it did there: an 8B checkpoint evicted at hour 60
# of a 125-hour RL run loses the whole run.

LAB="${PT_LAB:-/hpc_temp/${USER}/prob_token}"
REPO="${PT_REPO:-${HOME}/prob-token}"
MARKER_DIR="${PT_MARKER_DIR:-${HOME}/.prob_token}"

# The durable tier. BLL01_HOST is the ssh alias configured in Pythia's
# ~/.ssh/config (pythia/notes.md); the path is that box's /data/lab.
BLL01_HOST="${BLL01_HOST:-bll01}"
DURABLE="${PT_DURABLE:-/data/lab/prob_token}"

mkdir -p "${MARKER_DIR}" 2>/dev/null || true

pt_paths_report() {
    echo "  repo     ${REPO}"
    echo "  lab      ${LAB}  ($(df -hP "${LAB}" 2>/dev/null | tail -1 | awk '{print $4" free"}'))"
    echo "  durable  ${BLL01_HOST}:${DURABLE}"
    echo "  markers  ${MARKER_DIR}"
}

pt_require_lab() {
    mkdir -p "${LAB}" 2>/dev/null
    if [ ! -d "${LAB}" ]; then
        echo "FATAL: ${LAB} is unavailable." >&2
        echo "/hpc_temp is mounted on compute nodes only, so this is probably" >&2
        echo "running on a login node. Submit with sbatch." >&2
        exit 1
    fi
}

# See the eviction trap above. Called after staging AND on every skip.
pt_refresh_mtimes() {
    local path="$1"
    [ -e "${path}" ] && find "${path}" -exec touch {} + 2>/dev/null
    return 0
}

# Retries, because a single attempt is not a reachability test when several
# jobs start at once. Submitting four array-style jobs put all four on pgpu009
# simultaneously; three of them failed this check instantly (jobs 254982/3/5)
# while the fourth ran fine. bll01's sshd was throttling concurrent
# connections, not down -- so a one-shot check reports a permanent fatal error
# for a condition that clears in seconds, and it does it in PHASE alloc, which
# is before any staging and therefore wastes the whole allocation.
pt_check_bll01() {
    local attempts="${PT_BLL01_ATTEMPTS:-5}"
    local i delay=3
    for ((i = 1; i <= attempts; i++)); do
        if timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=15 \
                "${BLL01_HOST}" true 2>/dev/null; then
            [ "${i}" -gt 1 ] && echo "  reached ${BLL01_HOST} on attempt ${i}"
            return 0
        fi
        if [ "${i}" -lt "${attempts}" ]; then
            echo "  ${BLL01_HOST} unreachable (attempt ${i}/${attempts}); retrying in ${delay}s" >&2
            sleep "${delay}"
            delay=$((delay * 2))
        fi
    done
    echo "FATAL: cannot reach ${BLL01_HOST} over ssh after ${attempts} attempts." >&2
    echo "The reverse SSH from Pythia to bll01 is what makes the durable tier" >&2
    echo "reachable (pythia/notes.md). Check ~/.ssh/config and the key." >&2
    return 1
}

# How many GPUs this job was ALLOCATED.
#
# Never `nvidia-smi --list-gpus | wc -l`. That counts the node's cards, not the
# job's, and the two differ in both directions:
#
#   - too few: a job with no --gres line can see ZERO, and torch then dies with
#     "No available nccl backend found on device type cpu" after staging 31 GB
#     (job 255074, which also exposed the missing --gres in the first place);
#   - too many, which is worse: it can see cards ALLOCATED TO ANOTHER JOB and
#     run on them. The earlier free-form warm starts reported "gpus 8" from a
#     request for none, so they may well have been doing exactly that, and any
#     throughput number from them is unreliable.
#
# SLURM_GPUS_ON_NODE is the allocation; CUDA_VISIBLE_DEVICES is the fallback.
pt_gpu_count() {
    if [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then
        echo "${SLURM_GPUS_ON_NODE}"
        return 0
    fi
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c .
        return 0
    fi
    # No allocation information at all: outside SLURM, or a job with no --gres.
    # Report 0 rather than guessing, so the caller can refuse.
    echo 0
}

# Refuse to run a GPU job that was not given the cards it needs.
pt_require_gpus() {
    local want="${1:?pt_require_gpus N}"
    local got
    got="$(pt_gpu_count)"
    if [ "${got}" -ne "${want}" ]; then
        echo "FATAL: this job needs ${want} GPU(s) and was allocated ${got}." >&2
        echo "  SLURM_GPUS_ON_NODE='${SLURM_GPUS_ON_NODE:-}' CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}'" >&2
        echo "  Check the script's #SBATCH --gres=gpu: line." >&2
        return 1
    fi
    echo "  gpus allocated: ${got}"
    return 0
}

# The attention implementation for VeRL's FSDP model: SDPA (no flash-attn in
# the venv) unless the architecture refuses it. gpt-oss's attention sinks
# have no SDPA path in transformers (_supports_sdpa=False), so it gets eager;
# its SFT rows are <= ~5k tokens and gradient checkpointing holds one layer's
# scores at a time. ATTN_IMPL overrides.
pt_attn_impl() {
    if [ -n "${ATTN_IMPL:-}" ]; then echo "${ATTN_IMPL}"; return; fi
    if grep -q '"model_type": *"gpt_oss"' "$1/config.json" 2>/dev/null; then echo eager; else echo sdpa; fi
}

# True when MODEL_REL is on this node AND was built here (no staging marker).
# A copy that pt_stage put here goes back through pt_stage, whose source
# fingerprint re-fetches a regenerated model: the bare "config.json exists"
# test let job 335424 load the broken gpt-oss-20b bf16 a previous job had
# staged, after the durable copy was rebuilt.
pt_is_local_build() {
    local rel="$1" key
    key=$(echo "${rel}" | tr '/' '_')
    [ -f "${LAB}/${rel}/config.json" ] && [ ! -f "${LAB}/.staged_${key}.done" ]
}

# Stage one relative path from the durable tier into LAB.
#   pt_stage models/OpenForecaster-8B
# Idempotent via a .done marker, locked so concurrent jobs on a node do not
# race, and mtime-refreshed either way.
pt_stage() {
    local rel="$1"
    local src="${BLL01_HOST}:${DURABLE}/${rel}/"
    local dst="${LAB}/${rel}"
    local key
    key=$(echo "${rel}" | tr '/' '_')
    local marker="${LAB}/.staged_${key}.done"
    local lock="${LAB}/.staged_${key}.lock"

    mkdir -p "${dst}" "$(dirname "${lock}")"

    # Fingerprint the SOURCE, not just "did we stage this once".
    #
    # The marker alone is wrong, and it bit immediately: the prob_marker
    # checkpoint was regenerated on bll01 (rewritten by a different transformers
    # version), the marker from the earlier stage was still present, and the job
    # cheerfully reported "staged already" while the node held the OLD, BROKEN
    # copy. An arm trained from a silently stale checkpoint is the worst class of
    # failure in this project: it runs, it produces numbers, and the numbers are
    # for a model we did not think we were training.
    #
    # Total bytes plus newest mtime is enough to catch a regeneration, and costs
    # one ssh round trip against a 31 GB transfer.
    local fingerprint=""
    fingerprint=$(ssh -o BatchMode=yes "${BLL01_HOST}" \
        "cd '${DURABLE}/${rel}' 2>/dev/null && \
         find . -type f -printf '%s\n' | awk '{t+=\$1} END {printf \"%d\", t}' && \
         printf ':' && \
         find . -type f -printf '%T@\n' | sort -n | tail -1 | cut -d. -f1" 2>/dev/null)

    (
        flock 9
        if [ -f "${marker}" ]; then
            local recorded
            recorded=$(cat "${marker}" 2>/dev/null)
            if [ -n "${fingerprint}" ] && [ "${recorded}" != "${fingerprint}" ]; then
                echo "  source changed for ${rel}; restaging"
                echo "    was ${recorded}"
                echo "    now ${fingerprint}"
                rm -f "${marker}"
            else
                echo "  staged already: ${rel}"
                pt_refresh_mtimes "${dst}"
                exit 0
            fi
        fi
        echo "  staging ${rel} from ${BLL01_HOST} ..."
        # NO -z. Model weights are safetensors, which are incompressible, so
        # gzip just burns CPU and slows the transfer; reference/stage_data.sh hit
        # the same thing and dropped to --compress-level=1. --info=progress2
        # streams to the job log instead of being swallowed by a pipe, because
        # "staging ..." with nothing after it for ten minutes is indistinguishable
        # from a hang -- which is exactly how this looked on job 254448.
        if rsync -a --partial --size-only --info=progress2 \
                "${src}" "${dst}/"; then
            # Only mark done when rsync actually succeeded: marking regardless
            # lets a later job skip an incomplete copy (reference/stage_data.sh
            # learned this the hard way).
            pt_refresh_mtimes "${dst}"
            # The SOURCE fingerprint, so a later job can tell whether the
            # durable copy has been rewritten since. Falls back to a timestamp
            # if the fingerprint could not be taken, which degrades to the old
            # behaviour rather than failing the stage.
            if [ -n "${fingerprint}" ]; then
                printf '%s' "${fingerprint}" > "${marker}"
            else
                date +%s > "${marker}"
            fi
            echo "  staged ${rel} ($(du -sh "${dst}" 2>/dev/null | cut -f1))"
        else
            echo "  FATAL: staging ${rel} failed" >&2
            exit 1
        fi
    ) 9>"${lock}"
}

# Push a result back to the durable tier. Best effort with a loud warning:
# a finished run should not fail because bll01 is briefly unreachable, but
# silently losing a 125-GPU-hour result to the purge is worse.
pt_push() {
    local rel="$1"
    local src="${LAB}/${rel}"
    [ -e "${src}" ] || { echo "  pt_push: nothing at ${src}"; return 0; }
    # PT_PUSH_EXCLUDE is a space-separated list of rsync --exclude patterns.
    # Its reason is measured. A VeRL checkpoint is 92G, and about two thirds
    # of that is optimiser state: optim_world_size_4_rank_{0..3}.pt beside
    # the model shards. Nothing in this project resumes from one --
    # trainer.resume_mode=disable -- they exist only to be merged and
    # evaluated, and verl.model_merger reads the model shards alone.
    #
    # On 2026-11-06 five arms hit their step-114 checkpoint within four
    # minutes of each other and five 92G pushes went out at once. Two hours
    # later the link had moved 31G in total: continuous 29G, magnitude 670M,
    # direction 508M, bernoulli 422M, and gated_mag -- the arm with the best
    # validation -- exactly zero. At that rate the step-171 pushes would not
    # have finished before the jobs ended, and /hpc_temp is node-local, so a
    # checkpoint still there when its job exits is unreachable.
    #
    # Excluding the optimiser turns 92G into ~30G, which is the difference
    # between finishing and not.
    local _ex=()
    local _pat
    for _pat in ${PT_PUSH_EXCLUDE:-}; do _ex+=(--exclude="${_pat}"); done
    if [ "${#_ex[@]}" -gt 0 ]; then
        echo "  pushing ${rel} -> ${BLL01_HOST}:${DURABLE}/" \
             "(excluding ${PT_PUSH_EXCLUDE})"
    else
        echo "  pushing ${rel} -> ${BLL01_HOST}:${DURABLE}/"
    fi
    ssh -o BatchMode=yes "${BLL01_HOST}" "mkdir -p '${DURABLE}/$(dirname "${rel}")'" 2>/dev/null
    # --info=stats2, not progress2 as pt_stage uses. pt_stage streams progress
    # because "staging ..." with nothing after it for ten minutes is
    # indistinguishable from a hang (job 254448). A push does not need that:
    # pt_checkpoint_pusher announces each step with a timestamp BEFORE calling
    # here, so the anti-hang signal already exists, and progress2 writes ~4,000
    # characters of carriage-returned progress per push. With a pusher firing
    # every 180s across eight epochs that buries the training metrics the log
    # exists to carry.
    if rsync -a --partial --info=stats2 "${_ex[@]}" \
            "${src}" "${BLL01_HOST}:${DURABLE}/$(dirname "${rel}")/"; then
        echo "  pushed ${rel}"
    else
        echo "  WARNING: push of ${rel} FAILED. It is on /hpc_temp only and will" >&2
        echo "           be purged within 14 days. Re-run pt_push by hand." >&2
    fi
}

# Stage a single FILE (not a directory) from the durable tier.
pt_stage_file() {
    local rel="$1"
    local dst="${LAB}/${rel}"
    mkdir -p "$(dirname "${dst}")"

    # Fingerprint the SOURCE, exactly as pt_stage does for directories. This
    # used to reuse any existing file unconditionally, which is wrong for the
    # one file whose CONTENT decides what gets built:
    # requirements-verl.lock names the venv (venv-<sha256 prefix>), so a node
    # holding yesterday's lock would keep building yesterday's venv. Adding
    # openai-harmony to the lock would then have changed nothing, the rollout
    # would have died with the same ModuleNotFoundError, and the evidence
    # would have said the dependency was still missing rather than that the
    # lock never arrived.
    local fingerprint recorded
    local marker="${dst}.src"
    local lock="${dst}.lock"
    fingerprint=$(ssh -o BatchMode=yes "${BLL01_HOST}" \
        "stat -c '%s:%Y' '${DURABLE}/${rel}'" 2>/dev/null)

    # SERIALISED, like pt_stage. This used to be lock-free, which was fine
    # while the only staged file was a 4 KB lock file. The candidate pool is
    # 1.4 GB and an array job puts up to 8 tasks on one node, so without the
    # lock every task pulls its own copy of the same file over the same link
    # -- 11 GB of redundant transfer before any of them starts work, and the
    # last one to rename wins a race it did not need to enter.
    (
        flock 9
        if [ -f "${dst}" ]; then
            recorded=$(cat "${marker}" 2>/dev/null || echo "")
            if [ -z "${fingerprint}" ] || [ "${recorded}" = "${fingerprint}" ]; then
                touch "${dst}"
                exit 0
            fi
            echo "  ${rel} changed on ${BLL01_HOST}; restaging"
            echo "    was ${recorded:-<unrecorded>}"
            echo "    now ${fingerprint}"
        fi
        echo "  staging file ${rel} from ${BLL01_HOST}"
        # --partial so a killed transfer resumes rather than restarting, and
        # --info=progress2 so a 1.4 GB pull is distinguishable from a hang.
        if ! rsync -a --partial --info=progress2 \
                "${BLL01_HOST}:${DURABLE}/${rel}" "${dst}"; then
            echo "FATAL: could not stage ${rel} from ${BLL01_HOST}:${DURABLE}" >&2
            exit 1
        fi
        # Only after rsync succeeded, or a later task skips a partial copy.
        [ -n "${fingerprint}" ] && printf '%s' "${fingerprint}" > "${marker}"
        touch "${dst}"
    ) 9>"${lock}" || return 1
}

# Build (or reuse) the venv on THIS node from the pinned lock.
#
# Because /hpc_temp is node-local, a venv cannot be inherited from another
# job's node -- each job builds its own. Keyed by the lock's hash so a
# dependency change yields a new path rather than mutating a venv a concurrent
# job is importing from. Idempotent: on a warm node this is a no-op.
#
# Exports VENV and activates it.
# A SECOND venv, for the labelling stage only.
#
# Deliberately a sibling of pt_ensure_venv rather than a refactor of it. That
# function is load-bearing for every GPU job in this tree and its flash-attn
# pin is version-specific -- "the current PyPI wheel needs GLIBC_2.32 and
# these nodes are 2.28" -- so parameterising it to serve a filtering stage
# would put the whole pipeline behind one more edit. The duplication is the
# cheaper risk and this comment is the reason.
#
# Sets LABEL_VENV, not VENV, so a script that sources both cannot silently
# run the trainer under the labelling environment.
pt_ensure_label_venv() {
    export PATH="${HOME}/.local/bin:${PATH}"
    pt_stage_file "requirements-label.lock" || return 1
    local lock="${LAB}/requirements-label.lock"
    local hash
    hash=$(sha256sum "${lock}" | cut -c1-12)
    LABEL_VENV="${LAB}/venv-label-${hash}"
    local lockfile="${LAB}/.venv-label-${hash}.lock"
    # COMPLETENESS, not existence -- the same lesson as the other venv. A
    # killed install leaves an interpreter with no vllm in it, and every later
    # job on that node reports "venv present" and dies on the first import.
    local stamp="${LABEL_VENV}/.pt_label_complete"
    (
        flock 9
        if [ -x "${LABEL_VENV}/bin/python" ] && [ -f "${stamp}" ]; then
            echo "  label venv present: ${LABEL_VENV}"
            exit 0
        fi
        if [ -x "${LABEL_VENV}/bin/python" ]; then
            echo "  label venv ${LABEL_VENV} is INCOMPLETE; rebuilding"
            rm -rf "${LABEL_VENV}"
        fi
        echo "  building label venv ${LABEL_VENV} on $(hostname -s)"
        export UV_CACHE_DIR="${LAB}/.cache/uv-label-${SLURM_JOB_ID:-local}"
        export UV_LINK_MODE=copy
        # NODE-LOCAL RUST, and this is not a tidiness point.
        #
        # vllm 0.33 depends on llguidance, which has no wheel for this
        # platform and builds through maturin, which bootstraps a whole Rust
        # toolchain with puccinialin. puccinialin caches it under
        # XDG_CACHE_HOME, i.e. ~/.cache/puccinialin -- and $HOME is SHARED
        # NFS, while flock 9 above is node-local. So three jobs building this
        # venv on three different nodes are three concurrent writers to one
        # cargo install that nothing serialises.
        #
        # That is what happened to jobs 298904 and 298905: both died in
        # seconds on
        #
        #   CalledProcessError: '[.../cargo, --version]' returned exit 1
        #
        # from a toolchain that was being written by somebody else. The lock
        # cannot fix it because the contention is between nodes; making the
        # cache node-local removes the sharing instead. It also keeps 1.6 GB
        # of cargo and rustup off a 14G $HOME, which is what filled it.
        export XDG_CACHE_HOME="${LAB}/.cache/xdg-label-${SLURM_JOB_ID:-local}"
        export CARGO_HOME="${XDG_CACHE_HOME}/cargo"
        export RUSTUP_HOME="${XDG_CACHE_HOME}/rustup"
        mkdir -p "${XDG_CACHE_HOME}"
        uv venv --python 3.12 "${LABEL_VENV}" || exit 1
        # shellcheck disable=SC1091
        source "${LABEL_VENV}/bin/activate"
        for attempt in 1 2 3; do
            uv pip install --quiet -r "${lock}" && break
            echo "  install attempt ${attempt} failed; retrying" >&2
            [ "${attempt}" -lt 3 ] || exit 1
        done
        touch "${stamp}"
        rm -rf "${UV_CACHE_DIR}" "${XDG_CACHE_HOME}"
    ) 9>"${lockfile}" || {
        echo "FATAL: label venv build failed" >&2
        return 1
    }
    export LABEL_VENV
}

# The VeRL 0.9.1 training stack: surgery, SFT and RL for models the old
# stack cannot load (gemma-4, Qwen3.8). See requirements-verl09.in.
#
# Sets VERL09_VENV, not VENV, for the same reason pt_ensure_label_venv sets
# LABEL_VENV: a script that sources several provisioners must not be able to
# run one stack's trainer under another's interpreter by accident. And it is
# a THIRD function rather than a parameter to pt_ensure_venv, because that one
# is load-bearing for every measurement in notes/ and its pins are
# version-specific; parameterising it would put the old stack behind this
# port's edits.
pt_ensure_verl09_venv() {
    export PATH="${HOME}/.local/bin:${PATH}"
    # VERL09_LOCK picks the lock by NAME (under ${LAB}), so a new lock can be
    # tried by the jobs that need it while queued jobs keep the venv they
    # were measured on -- this file is read at job START, not at submit, so
    # replacing the default lock would change jobs already in the queue.
    local lockname="${VERL09_LOCK:-requirements-verl09.lock}"
    case "${lockname}" in
        requirements-verl09*.lock) ;;
        *) echo "FATAL: VERL09_LOCK must be requirements-verl09*.lock, got '${lockname}'" >&2
           return 1 ;;
    esac
    pt_stage_file "${lockname}" || return 1
    local lock="${LAB}/${lockname}"
    local hash
    hash=$(sha256sum "${lock}" | cut -c1-12)
    VERL09_VENV="${LAB}/venv-verl09-${hash}"
    local lockfile="${LAB}/.venv-verl09-${hash}.lock"
    # COMPLETENESS, not existence: a killed install leaves an interpreter with
    # no vllm in it, and every later job on the node would report "present".
    local stamp="${VERL09_VENV}/.pt_verl09_complete"
    (
        flock 9
        if [ -x "${VERL09_VENV}/bin/python" ] && [ -f "${stamp}" ]; then
            echo "  verl09 venv present: ${VERL09_VENV}"
            exit 0
        fi
        if [ -x "${VERL09_VENV}/bin/python" ]; then
            echo "  verl09 venv ${VERL09_VENV} is INCOMPLETE; rebuilding"
            rm -rf "${VERL09_VENV}"
        fi
        echo "  building verl09 venv ${VERL09_VENV} on $(hostname -s)"
        # Node-local caches, for the reason spelled out in
        # pt_ensure_label_venv: $HOME is shared NFS and flock is per node.
        export UV_CACHE_DIR="${LAB}/.cache/uv-verl09-${SLURM_JOB_ID:-local}"
        export UV_LINK_MODE=copy
        export XDG_CACHE_HOME="${LAB}/.cache/xdg-verl09-${SLURM_JOB_ID:-local}"
        export CARGO_HOME="${XDG_CACHE_HOME}/cargo"
        export RUSTUP_HOME="${XDG_CACHE_HOME}/rustup"
        mkdir -p "${XDG_CACHE_HOME}"
        uv venv --python 3.12 "${VERL09_VENV}" || exit 1
        # shellcheck disable=SC1091
        source "${VERL09_VENV}/bin/activate"
        # The lock carries its own --index-url / --extra-index-url lines, so
        # torch resolves to the cu130 build it was locked against.
        for attempt in 1 2 3; do
            uv pip install --quiet --index-strategy unsafe-best-match \
                -r "${lock}" && break
            echo "  install attempt ${attempt} failed; retrying" >&2
            [ "${attempt}" -lt 3 ] || exit 1
        done
        touch "${stamp}"
        rm -rf "${UV_CACHE_DIR}" "${XDG_CACHE_HOME}"
    ) 9>"${lockfile}" || {
        echo "FATAL: verl09 venv build failed" >&2
        return 1
    }
    export VERL09_VENV
}



# pt_require_space <dir> <mib> -- refuse to start if a write target is full.
#
# Job 298864 spent nine minutes of a two-GPU allocation loading a 48 GiB
# checkpoint and judging all 16,034 pairs in 5m16s, then threw every verdict
# away on
#
#   OSError: [Errno 28] No space left on device:
#     'data/news_match/relevance_val_gemma-4-26B-A4B-it.jsonl'
#
# $HOME is 14G on this cluster and it was at 100%, 0 bytes free. The work was
# already done and correct; only the write failed, and the failure arrived
# after the expensive part rather than before it. That is the shape worth
# guarding: a cheap check at the top converts a wasted allocation into a
# message at submit time.
#
# Results belong under ${LAB} and go to DURABLE via pt_push, so the first
# fix is to stop writing them into $HOME at all. This is the backstop for
# the places that still do -- the slurm-*.out log itself, for one, which
# SLURM opens before any of this code runs.
pt_require_space() {
    local dir="${1:?pt_require_space needs a directory}"
    local want_mib="${2:-512}"
    mkdir -p "${dir}" 2>/dev/null
    local avail
    avail=$(df -Pm "${dir}" 2>/dev/null | awk 'NR==2 {print $4}')
    if [ -z "${avail}" ]; then
        echo "  pt_require_space: cannot read free space for ${dir}" >&2
        return 0
    fi
    echo "  free space ${avail} MiB at ${dir} (need ${want_mib})"
    if [ "${avail}" -lt "${want_mib}" ]; then
        echo "FATAL: ${dir} has ${avail} MiB free, need ${want_mib}." >&2
        echo "  A full filesystem fails AFTER the GPU work, not before it" >&2
        echo "  (job 298864 lost a complete 16,034-pair pass this way)." >&2
        echo "  \$HOME is only 14G here; results belong under \${LAB} and" >&2
        echo "  reach the durable tier with pt_push." >&2
        return 1
    fi
    return 0
}

# ── EXIT HANDLERS THAT COMPOSE ───────────────────────────────────────────────
#
# `trap cmd EXIT` REPLACES any existing EXIT trap, silently. Proven rather
# than assumed:
#
#   mine() { echo "MINE RAN"; }
#   trap mine EXIT
#   trap 'echo UTIL RAN' EXIT   # -> only "UTIL RAN" ever prints
#
# and util_start() does exactly that second line -- `trap 'util_stop' EXIT
# INT TERM`. So any script that registered an archive trap BEFORE calling
# util_start has had it thrown away since the day gpu_util.sh gained the
# sampler:
#
#   slurm_relevance_scale.sh   trap _archive EXIT   then util_start
#   slurm_continued_rl.sh      trap pt_archive_run EXIT/TERM/INT, then
#                              util_start  <- the 125-GPU-hour job
#   slurm_fit_input.sh         trap pt_push_out EXIT/TERM/INT, then util_start
#
# and the one script that got the order right, slurm_eval_market.sh, clobbers
# util_stop instead and leaves a stray nvidia-smi for the next job on the node.
#
# Neither failure is visible: the job completes, exit 0, and the only symptom
# is that nothing reached the durable tier. The 299049 shards finished at
# 91.7% mean GPU utilisation and pushed nothing.
#
# A rule about ordering would be the wrong fix -- tests/ is full of
# invariants that were reintroduced by the next edit. So registration
# composes instead, and ordering stops mattering.
PT_EXIT_HANDLERS=()

_pt_run_exit_handlers() {
    local rc=$? i
    # LIFO. The last handler registered is the most specific -- a job
    # registers the sampler first and its archive second, and the archive
    # wants to run while the trace is still being written, not after.
    for ((i = ${#PT_EXIT_HANDLERS[@]} - 1; i >= 0; i--)); do
        eval "${PT_EXIT_HANDLERS[i]}" || true
    done
    return "${rc}"
}

# pt_on_exit 'some command' -- run it on every exit path, alongside the others.
pt_on_exit() {
    local cmd="${1:?pt_on_exit needs a command}"
    PT_EXIT_HANDLERS+=("${cmd}")
    # Registered once. Re-registering would be harmless but makes `trap -p`
    # harder to read when something has gone wrong.
    if [ "${#PT_EXIT_HANDLERS[@]}" -eq 1 ]; then
        trap _pt_run_exit_handlers EXIT
        # A signal trap that exits makes bash run the EXIT trap too, so the
        # handlers need registering in exactly one place. 143 = 128+SIGTERM,
        # 130 = 128+SIGINT, which is what the shell would have reported.
        trap 'exit 143' TERM
        trap 'exit 130' INT
    fi
}
