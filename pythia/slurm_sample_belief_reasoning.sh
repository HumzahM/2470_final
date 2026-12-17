#!/bin/bash
#SBATCH --account=pi-bll
#SBATCH --partition=short_hopper
#SBATCH --gres=gpu:1
# UNTYPED, for the reason recorded in slurm_eval_market.sh: a typed
# gpu:h200:1 excluded the H100 nodes and refused to schedule at all.
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-05:00:00
#SBATCH --job-name=pt-chains
#SBATCH --output=slurm-chains-%j.out
#
# Generate the stage-3 belief-updating SFT data: full-length reasoning,
# sampled from the arm's OWN stage-2 model. See
# scripts/sample_belief_reasoning.py for why self-sampled per arm, and why
# the target keeps the model's own answer rather than p_after.
#
# RUN THE CANARY FIRST. LIMIT=100 K=1 measures chain length, think rate,
# marker position and throughput in minutes, and those four numbers are what
# size the real run. The previous belief SFT was built without measuring any
# of them and produced 11-token targets.
#
#   LIMIT=100 K=1 ARM=... MODEL_REL=... sbatch this

set -uo pipefail

PYTHIA_DIR="${PT_REPO:-${HOME}/prob-token}/pythia"
# shellcheck source=/dev/null
. "${PYTHIA_DIR}/lib/paths.sh"
# AND gpu_util.sh, because this script CALLS util_start/util_wait/util_report.
# It did not source it, and under `set -uo pipefail` a missing function is not
# fatal -- so job 316370 printed three "command not found" lines, orphaned the
# python it had already launched with `&`, and exited 127 as "no usable
# output". Every other GPU launcher here sources it; this one was added in
# 3441283 with the calls and without the line, and no job ran it until now.
source "${PYTHIA_DIR}/lib/gpu_util.sh"

ARM="${ARM:?set ARM=baseline|prob_marker}"
MODEL_REL="${MODEL_REL:?set MODEL_REL=merged/<dir>}"
SPLIT="${SPLIT:-news_match/split_scaled_h72}"
# WHICH HALF. `train` is the stage-3 SFT target set. `test` is the LATER
# half, and sampling it is legitimate for exactly one purpose: the
# validation targets make_market_data.py writes, whose loss is meaningless
# if train targets carry a chain and val targets do not. It is NOT
# legitimate as extra SFT data -- the test half is the headline eval set,
# and the split is cluster-purged so that stage 3 never trains on what it
# is scored on. The half is in the output filename so the two can never be
# handed to --chains in place of each other.
HALF="${HALF:-train}"
case "${HALF}" in
    train|test) ;;
    *) echo "FATAL: HALF=${HALF}, expected train or test" >&2; exit 1 ;;
esac
EVENTS="${EVENTS:-${LAB}/${SPLIT}_${HALF}.jsonl}"
# EVENTS_REL: any events file under ${LAB}, e.g. the forecasting questions
# (EVENTS_REL=data/binary_questions/questions_trainval.jsonl).
[ -n "${EVENTS_REL:-}" ] && EVENTS="${LAB}/${EVENTS_REL}"
LIMIT="${LIMIT:-4000}"
K="${K:-4}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}"
MAX_NEWS="${MAX_NEWS:-8}"
# DUMP_RAW=1 writes every candidate, kept or dropped, beside the log. Off by
# default because it is roughly k x the output size; worth it on any run
# whose drop count needs explaining. `set -u` is on, so it needs a default.
DUMP_RAW="${DUMP_RAW:-}"
BODY_CHARS="${BODY_CHARS:-2000}"

# THE PROMPT, which goes into the chains and therefore into the stage-3
# targets built from them. In the output name as well: chains sampled under
# two prompts are two datasets, and the sampler's own event-pool tag exists
# for exactly this reason.
PROMPT_VARIANT="${PROMPT_VARIANT:-none}"

echo "arm ${ARM}  half ${HALF}  limit ${LIMIT}  k ${K}"
echo "prompt ${PROMPT_VARIANT}"
echo "model_rel ${MODEL_REL}"

# Already local? Then do not stage over it -- pt_stage keys on a
# .staged_*.done marker and a locally BUILT directory has none, so it would
# rsync a partial copy from durable on top of a good model.
if pt_is_local_build "${MODEL_REL}"; then
    echo "  model already on $(hostname -s): ${MODEL_REL} (not staging)"
else
    pt_stage "${MODEL_REL}" || { echo "FATAL: could not stage ${MODEL_REL}" >&2; exit 1; }
fi
MODEL="${LAB}/${MODEL_REL}"

# STAGE THE FILE THIS WILL READ, derived from EVENTS -- not the default
# name. This used to stage "${SPLIT}_${HALF}.jsonl" whatever EVENTS said, so
# a custom events file (the moved-market cut, for instance) staged the
# UNFILTERED split under its own name and then died opening the one it was
# told to use. slurm_eval_market.sh has derived it from EVENTS for a while;
# this is the same seam, one launcher later. An EVENTS pointed outside ${LAB}
# is taken as given, exactly as the eval takes it.
case "${EVENTS}" in
    # Always through pt_stage_file, which restages a file whose source changed.
    "${LAB}"/*) pt_stage_file "${EVENTS#${LAB}/}" || {
        echo "FATAL: could not stage ${EVENTS#${LAB}/}" >&2; exit 1; } ;;
esac
[ -f "${EVENTS}" ] || { echo "FATAL: no events file ${EVENTS}" >&2; exit 1; }
echo "events rows  $(wc -l < "${EVENTS}")"

REPO="${PT_REPO:-${HOME}/prob-token}"
pt_ensure_label_venv || exit 1
PY="${LABEL_VENV}/bin/python"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
# Per-job, node-local compile caches: a shared NFS cache gave two gemma
# eval cells "Stale file handle" in the engine core (jobs 323881, 323884).
export VLLM_CACHE_ROOT="${LAB}/.cache/vllm-${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="${LAB}/.cache/inductor-${SLURM_JOB_ID:-local}"
export TRITON_CACHE_DIR="${LAB}/.cache/triton-${SLURM_JOB_ID:-local}"
mkdir -p "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"
echo "interpreter  ${PY} ($("${PY}" -V 2>&1))"

export HF_HOME="${LAB}/hf-cache"
export HF_HUB_OFFLINE=1
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

TAG="$(basename "${MODEL_REL}")"
# THE EVENT CUT BELONGS IN THE NAME. This path carried arm, prior, half, k
# and n -- everything except WHICH EVENTS were sampled. So a run over the
# moved-market cut would have written filtered chains over the unfiltered
# file of the same name, and the only surviving difference would have been
# the slurm log. The arms' own launchers refuse a prior/arm mismatch for
# this reason; the event pool is the same kind of fact.
#
# Empty when EVENTS is the split's own half, so every existing name is
# unchanged and this does not orphan the chains already on disk.
# BESIDE THE EVENT TAG, not two hundred lines above it. The name is built
# from both, `set -u` is on, and a derivation that lives away from its use is
# how one of them ends up unbound in a fragment that looks complete.
EV_SUFFIX=""
[ "${PROMPT_VARIANT}" != none ] && EV_SUFFIX="-p${PROMPT_VARIANT}"
_EV_BASE="$(basename "${EVENTS}" .jsonl)"
_EV_DEFAULT="$(basename "${SPLIT}")_${HALF}"
if [ "${_EV_BASE}" = "${_EV_DEFAULT}" ]; then
    EV_TAG=""
elif [ "${_EV_BASE}" != "${_EV_BASE#"${_EV_DEFAULT}"}" ]; then
    # The usual case: a cut of this half, named after it. Keep the part that
    # differs -- "..._train_moved005" -> "-moved005".
    EV_TAG="-$(printf "%s" "${_EV_BASE#"${_EV_DEFAULT}"}" | sed "s/^[-_]*//")"
else
    # Something unrelated. Use the whole basename rather than guess, because
    # a wrong-but-plausible tag is worse than a long one.
    EV_TAG="-${_EV_BASE}"
fi
# printf, NOT echo: `echo "" | tr -c ...` turns the trailing newline into a
# dash, so the unfiltered name came out "...-n4000-.jsonl" and every chain
# file already on disk would have been orphaned by a stray hyphen.
[ -n "${EV_TAG}" ] && \
    EV_TAG="$(printf '%s' "${EV_TAG}" | tr -c 'A-Za-z0-9._-' '-')"
# THE MODEL, FOR A BASE CHECKPOINT. Sampling the same events from three base
# models under one name writes three runs into ONE file, each overwriting the
# last -- the gold port samples Qwen3-8B, Qwen3.8-27B and gemma-4 on the same
# 290 events. Scoped to models/* because every chain file already on disk was
# sampled from a merged/<arm> stage-2 model and must keep its name
# (TestTheChainNameCarriesTheEventCut). Derived HERE, beside its use, for the
# reason the event tag is: under `set -u` a variable from forty lines up is
# how a fragment that looks complete ends up unbound -- which is exactly how
# the first version of this line failed.
case "${MODEL_REL:-}" in
    models/*) M_SUFFIX="-m$(basename "${MODEL_REL}")" ;;
    *)        M_SUFFIX="" ;;
esac
# CHAIN_TAG names a RE-SAMPLE of an existing cut, so it cannot overwrite the
# chains earlier fold data was built from (the all-K resample of 2026-11-19,
# CHAIN_TAG=-all8, keeps every candidate via DUMP_RAW for the SFT variants).
CHAIN_TAG="${CHAIN_TAG:-}"
case "${CHAIN_TAG}" in ''|-[A-Za-z0-9._]*) ;; *) echo "FATAL: CHAIN_TAG must be empty or start with '-'" >&2; exit 1 ;; esac
OUT_REL="data/belief_sft_chains/${ARM}-text-${HALF}-k${K}-n${LIMIT}${EV_TAG}${EV_SUFFIX}${M_SUFFIX}${CHAIN_TAG}.jsonl"
OUT="${LAB}/${OUT_REL}"
mkdir -p "$(dirname "${OUT}")"

# SAMPLE THE GPU. A generation job that sits half idle looks identical in
# the log to a saturated one, and tests/test_gpu_jobs_are_measured.py refuses
# a launcher that holds a card without measuring it -- which it did to the
# first version of this file.
LOG_DIR="${LAB}/runs/belief-chains/${ARM}-text/${SLURM_JOB_ID:-local}"
mkdir -p "${LOG_DIR}"
util_start "${LOG_DIR}"

cd "${REPO}"
"${PY}" scripts/sample_belief_reasoning.py \
    --model "${MODEL}" --arm "${ARM}" \
    --events "${EVENTS}" --out "${OUT}" \
    --limit "${LIMIT}" --k "${K}" --temperature "${TEMPERATURE}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --max-model-len "${MAX_MODEL_LEN:-16384}" --gpu-frac "${GPU_FRAC:-0.90}" \
    --max-news "${MAX_NEWS}" --body-chars "${BODY_CHARS}" \
    --prompt-variant "${PROMPT_VARIANT}" \
    ${DUMP_RAW:+--dump-raw "${OUT%.jsonl}.raw.jsonl"} \
    2>&1 | tee "${LOG_DIR}/sample.log" &
PID=$!
util_wait "${PID}" && RC=0 || RC=$?
util_report

# PUSH IT. /hpc_temp is node-local and pam_slurm_adopt refuses ssh to a node
# where you hold no job, so an unpushed output is unreachable the moment this
# job ends and purged within a fortnight regardless.
if [ "${RC}" -eq 0 ] && [ -s "${OUT}" ]; then
    pt_push "${OUT_REL}" || echo "WARNING: generated data but could not push it" >&2
    # Every candidate, beside the chains: the SFT variants and the all-K head
    # fits read it, so it must reach durable, not stay in a node's run dir.
    if [ -n "${DUMP_RAW}" ] && [ -f "${OUT%.jsonl}.raw.jsonl" ]; then
        pt_push "${OUT_REL%.jsonl}.raw.jsonl" || echo "WARNING: could not push the raw candidates" >&2
    fi
    echo "  rows: $(wc -l < "${OUT}")  bytes: $(stat -c%s "${OUT}")"
else
    echo "FATAL: no usable output (rc=${RC})" >&2
fi
exit "${RC}"
