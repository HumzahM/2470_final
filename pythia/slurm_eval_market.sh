#!/bin/bash
#SBATCH --account=pi-bll
#SBATCH --partition=short_hopper
#SBATCH --gres=gpu:1
# UNTYPED. This was gpu:h200:1, and pgpu009 has h100s, so pinning an eval
# there -- which is where bernoulli/text's merged model happens to live --
# failed outright with "Requested node configuration is not available". The
# eval needs one card to run vLLM; it does not need a particular one, and
# this project has already paid for a typed pin once: the SFT jobs would not
# schedule until the H200 request became an untyped gpu:2.
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 5h, not 2h. The baseline arm took 1h53m for 213 rows and the marker arm
# was killed at the 2h wall with nothing written -- generation is saved only
# after every row completes, so a timeout loses the whole run. The marker arm
# is slower because more of its completions run long.
#SBATCH --time=0-05:00:00
#SBATCH --signal=B:USR1@600
# Ten minutes' warning before the wall. The generation loop checkpoints its
# completions, but the checkpoint is on NODE-LOCAL scratch -- so without a
# signal the push never runs and the partial is as lost as no partial at all.
#SBATCH --job-name=pt-evalmkt
#SBATCH --output=slurm-evalmkt-%j.out
#
# The post-news prior-adjustment test: given a real market price at t, the
# Reuters stories published in (t, t+h], and the question, estimate the price
# actually realised at t+h.
#
# WHAT IT DOES AND DOES NOT SHOW. The target is a CONTINUOUS market price,
# and the text channel clusters on round numbers, so this plays to the native
# channel's strength on purpose: it measures whether an arm can NAME a number
# precisely. It is NOT evidence of better reasoning about evidence. Spearman
# is reported beside MAE as the partial answer -- if the marker arm only
# writes numbers better, its ORDERING of events will not improve.
#
# Both arms get the SAME prompt; only the output format differs, which is how
# they were trained. Changing the input too would confound the readout with
# the prompt.

set -uo pipefail

PYTHIA_DIR="${PT_REPO:-${HOME}/prob-token}/pythia"
# shellcheck source=/dev/null
. "${PYTHIA_DIR}/lib/paths.sh"

ARM="${ARM:?set ARM=baseline|prob_marker}"
# No default. Every arm peaks at a different step and "latest" would silently
# evaluate a degraded model -- 291996's step 84 validated WORSE than its
# untrained step 0, so the wrong checkpoint is not a small error here.
MODEL_REL="${MODEL_REL:?set MODEL_REL=merged/<dir>}"
# THE HELD-OUT LATER HALF, staged from the durable tier. This used to default
# to data/market_moves/events_selected.jsonl -- the 1,711-event file the
# project started from -- while RL now trains on the 44,352-event EARLIER half
# of the 92,428-event scaled set. The two files were built from the same source
# months apart and nothing related them, so the headline number would have been
# measured partly on the arms' own training data. SPLIT names the pair;
# HELD_OUT_AGAINST is the training half, and the eval refuses any event whose
# cluster appears in it.
SPLIT="${SPLIT:-news_match/split_scaled_h72}"
EVENTS="${EVENTS:-${LAB}/${SPLIT}_test.jsonl}"
# `:-` WOULD BREAK THE DOCUMENTED ESCAPE HATCH. The FATAL below tells the
# caller to "Set HELD_OUT_AGAINST= to skip", and `${VAR:-default}` substitutes
# the default when VAR is EMPTY as well as when it is unset -- so the one
# instruction the error message gives could not be followed, and job 312328
# died on a leak check that did not apply to it. `${VAR-default}` honours an
# explicitly empty value, which is what "set it to empty" has to mean.
#
# WHEN SKIPPING IS LEGITIMATE: a model that never trained on market events at
# all -- a baseline arm warm-started from the binary/belief SFT, say -- is
# held out on every market event by construction, and checking it against the
# market RL train split tests a leak that cannot exist. 312328 refused 421 of
# 775 events on exactly that false positive.
HELD_OUT_AGAINST="${HELD_OUT_AGAINST-${LAB}/${SPLIT}_train.jsonl}"
MAX_NEWS="${MAX_NEWS:-8}"
BODY_CHARS="${BODY_CHARS:-2000}"
N="${N:-0}"
# SELF-CONSISTENCY. SAMPLES=K draws K completions per event and records every
# parsed probability in the sidecar as p_samples; p_text stays the FIRST
# sample, so one run yields both the single-sample condition and the
# mean-of-K condition on identical rows.
#
# TEMPERATURE defaults to 0 and MUST be raised for K > 1 -- at 0 the K
# samples are the same string. The eval refuses that combination rather than
# bumping the temperature itself, because the temperature is part of the
# condition every number in notes/ was measured under. Guarded here too, so
# the refusal costs a second rather than a node allocation and a model load.
SAMPLES="${SAMPLES:-1}"
TEMPERATURE="${TEMPERATURE:-0}"
case "${SAMPLES}" in
    ''|*[!0-9]*) echo "FATAL: SAMPLES must be a positive integer, got '${SAMPLES}'" >&2; exit 1 ;;
esac
if [ "${SAMPLES}" -lt 1 ]; then
    echo "FATAL: SAMPLES must be >= 1, got ${SAMPLES}" >&2; exit 1
fi
if [ "${SAMPLES}" -gt 1 ]; then
    case "${TEMPERATURE}" in
        0|0.0|0.00) echo "FATAL: SAMPLES=${SAMPLES} with TEMPERATURE=${TEMPERATURE}:" >&2
                    echo "  at temperature 0 every sample is the same string, so the" >&2
                    echo "  run would cost ${SAMPLES}x and measure the single-sample" >&2
                    echo "  condition. Pass TEMPERATURE=0.7 (or similar)." >&2
                    exit 1 ;;
    esac
fi
# FROM_COMPLETIONS: re-score a saved generation instead of regenerating. The
# path is relative to the durable tier, as pt_stage_file expects. The readout
# is a single forward pass per row against the autoregressive loop that
# produced the completions, so this is minutes rather than over an hour --
# which is the point of saving them.
FROM_COMPLETIONS="${FROM_COMPLETIONS:-}"
# HEAD_FILE: which fitted head the marker arm reads (default: the model dir's
# prob_head.pt). The SFT study fits several heads on one backbone; each is a
# separate result, so it is in the run name.
HEAD_FILE="${HEAD_FILE:-}"
case "${HEAD_FILE}" in ''|prob_head*.pt) ;; *) echo "FATAL: HEAD_FILE must be a prob_head*.pt name" >&2; exit 1 ;; esac
# FORCE_MARKER=1 (marker arm): stop at <probability> or 16 tokens before the
# cap and append <|prob|>, as PT_FORCE_MARKER does in RL -- every row is read
# by the head. In the run name.
FORCE_MARKER="${FORCE_MARKER:-0}"
case "${FORCE_MARKER}" in 0|1) ;; *) echo "FATAL: FORCE_MARKER must be 0 or 1" >&2; exit 1 ;; esac
# THE TOKEN BUDGET IS PER MODEL, and a cap hit is a PARSE FAILURE, not a
# truncated answer: the <probability> span is the last thing the completion
# writes, so a run that saturates the cap loses the row entirely. Qwen3-8B
# has a median 1,668 response tokens and 8192 is ample. Qwen3.8-27B reasons
# far longer -- job 321778 measured a median of 6,817 with 2 of 8 prompts
# hitting the 8192 cap and one row unparsed -- so a model like that needs a
# bigger budget AND a context window to hold it. MAX_MODEL_LEN must exceed
# prompt + MAX_NEW_TOKENS or vLLM refuses the request outright.
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_FRAC="${GPU_FRAC:-0.85}"
# BACKEND=vllm for generation. The HF path took 17h20m for 1,711 rows; the
# head does not need to be in the engine because the readout is already a
# separate forward pass. VLLM_WORKER_MULTIPROC_METHOD is set below for the
# same reason every other vLLM job here sets it.
BACKEND="${BACKEND:-vllm}"

echo "arm          ${ARM}"
echo "model_rel    ${MODEL_REL}"
echo "events       ${EVENTS}"

# ALREADY HERE? Then do not stage over it. slurm_merge_ckpt.sh has had this
# guard for its own source for a long time (`if [ ! -d "${src}" ]`); the eval
# did not, and that is what made a node-local merged model unusable.
#
# It matters because the durable tier is not always usable. On 2026-11-06
# bll01 was at load average 85 with 34 users: ssh answered in 0.55s while a
# 200 MB write did not finish in 60, five 92G checkpoint pushes moved 31G in
# two hours, and four node-pinned merges produced correct 16G models and then
# died on their walls trying to push them. The models were sitting on the
# training nodes' /hpc_temp the whole time, which is exactly where an eval
# pinned to that node can read them.
#
# Staging over a local directory would also be destructive here: pt_stage
# keys on a .staged_*.done marker, a locally BUILT directory has none, so it
# would rsync whatever partial copy durable happens to hold on top of a good
# model.
if pt_is_local_build "${MODEL_REL}"; then
    echo "  model already on $(hostname -s): ${MODEL_REL} (not staging)"
else
    pt_stage "${MODEL_REL}" || { echo "FATAL: could not stage ${MODEL_REL}" >&2; exit 1; }
fi
# THE PROCESSOR CONFIGS, even when the model was already on this node. They
# were added to durable copies AFTER some nodes had staged them (gemma-4 /
# Qwen3.8 marker dirs, 2026-11-19), and vLLM refuses a multimodal
# architecture without them ("Can't load feature extractor", 325709 on
# pgpu019's stale copy). Small files, fetched only when missing; absent at the
# source is not an error.
for _pf in processor_config.json preprocessor_config.json video_preprocessor_config.json; do
    if [ ! -f "${LAB}/${MODEL_REL}/${_pf}" ]; then
        pt_stage_file "${MODEL_REL}/${_pf}" >/dev/null 2>&1 || true
    fi
done
MODEL="${LAB}/${MODEL_REL}"

# A marker arm with no head in its directory would silently fall back to
# parsing text, which is the BASELINE's channel -- the run would complete and
# the comparison would be arm-against-itself.
if [ "${ARM}" != "baseline" ]; then
    if ! ls "${MODEL}"/prob_head*.pt >/dev/null 2>&1; then
        echo "FATAL: ${ARM} needs a prob_head*.pt in ${MODEL}; without one the" >&2
        echo "readout falls back to text and this measures the baseline twice." >&2
        exit 1
    fi
fi

# The label venv (vLLM 0.33): every gold eval in results/ ran under it, and
# run names carry "-label" for that reason.
pt_ensure_label_venv || exit 1
PY="${LABEL_VENV}/bin/python"
# This venv cannot JIT FlashInfer's sampler; without this the engine core dies
# after the model loads, which reads as an OOM and is not one (job 321774).
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
echo "interpreter  ${PY} ($("${PY}" -V 2>&1))"

# PER-JOB AND NODE-LOCAL, for the same reason paths.sh makes the uv and
# cargo caches node-local: the contention is between concurrent jobs and a
# lock cannot fix it, so the sharing is what has to go.
#
# vLLM compiles the model with inductor and caches the result. Left at its
# default that cache is ~/.cache under SHARED NFS $HOME, and a sweep runs
# several engines against one cache at once. Two gemma cells (jobs 323881 and
# 323884) died in the engine core on
#
#   AttributeError: 'CompiledKernel' object has no attribute 'module'
#   OSError: [Errno 116] Stale file handle
#
# while the two cells of the same model that reached compilation first
# completed. "Engine core initialization failed" is all the parent reports,
# which reads as an OOM and is not one.
export VLLM_CACHE_ROOT="${LAB}/.cache/vllm-${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="${LAB}/.cache/inductor-${SLURM_JOB_ID:-local}"
export TRITON_CACHE_DIR="${LAB}/.cache/triton-${SLURM_JOB_ID:-local}"
mkdir -p "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"
export HF_HOME="${LAB}/hf-cache"
export HF_HUB_OFFLINE=1          # compute nodes have no outbound network
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"
# THE EVENT'S DATE IN THE TEMPLATE (prob_token.chat_dates). Idempotent: a
# patched or date-free template (Qwen, gemma) is left alone; a stock Llama /
# gpt-oss template in a trained checkpoint is patched before it renders a
# prompt dated 26 Jul 2024 or the wall clock.
_DK="$("${PY}" -m prob_token.chat_dates "${MODEL}" | awk '{print $NF}')" \
    || { echo "FATAL: could not check the chat template's date slot in ${MODEL}" >&2; exit 1; }
echo "chat dates   ${_DK}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd "${REPO}"

# Staged, not assumed: the split halves live on the durable tier (407 MB test,
# 736 MB train) and /hpc_temp is node-local, so a node that has never run this
# eval has neither. Only the ones under ${LAB} -- an EVENTS pointed somewhere
# else by hand is taken as given.
for _f in "${EVENTS}" "${HELD_OUT_AGAINST}"; do
    case "${_f}" in
        # Always through pt_stage_file: it reuses a copy whose source
        # fingerprint matches and restages one that changed. Skipping it when
        # a copy existed kept a node's stale questions_test.jsonl after the
        # forecasting split was rebuilt (2026-12-07).
        "${LAB}"/*) pt_stage_file "${_f#${LAB}/}" || {
            echo "FATAL: could not stage ${_f#${LAB}/}" >&2; exit 1; } ;;
    esac
done
[ -f "${EVENTS}" ] || { echo "FATAL: no events file ${EVENTS}" >&2; exit 1; }
echo "events rows  $(wc -l < "${EVENTS}")"
if [ -n "${HELD_OUT_AGAINST}" ]; then
    [ -f "${HELD_OUT_AGAINST}" ] || {
        echo "FATAL: no training events at ${HELD_OUT_AGAINST}; the eval" >&2
        echo "cannot prove it is held out. Set HELD_OUT_AGAINST= to skip," >&2
        echo "which makes the number unpublishable rather than wrong." >&2
        exit 1; }
    echo "held out vs  ${HELD_OUT_AGAINST} ($(wc -l < "${HELD_OUT_AGAINST}") rows)"
fi

# THE PROMPT VARIANT. "none" reproduces every number measured before the
# variant existed and is the default; "anchor" adds the move-size clause.
PROMPT_VARIANT="${PROMPT_VARIANT:-none}"
# WHAT IS ASKED FOR, a separate axis from the variant: "price" is the
# original ("estimate what the market price was") and renders
# byte-identically, "event" asks for the probability the question resolves
# Yes. The target is p_after either way, so `event` scores a BELIEF against a
# MARKET REVISION -- the two are not the same quantity and a win means the
# framings agree more, not that the forecast is better.
ASK="${ASK:-price}"
echo "prompt       ${PROMPT_VARIANT}  ask=${ASK}"
[ "${ORACLE:-0}" = 1 ] && echo "ORACLE       DIRECTION IS IN THE PROMPT -- diagnostic only, not a benchmark"
echo "sampling     samples=${SAMPLES} temperature=${TEMPERATURE}"
echo "budget       max_new_tokens=${MAX_NEW_TOKENS} max_model_len=${MAX_MODEL_LEN} gpu_frac=${GPU_FRAC}"

TAG="$(basename "${MODEL_REL}")"
# IN THE NAME, like the channel. One checkpoint scored under two prompts is
# two results, and that pair IS the measurement -- the whole reason to run
# the variant. Sharing a path would have the second overwrite the first.
[ "${PROMPT_VARIANT}" != none ] && TAG="${TAG}-p${PROMPT_VARIANT}"
[ -n "${HEAD_FILE}" ] && TAG="${TAG}-h$(basename "${HEAD_FILE}" .pt | sed 's/^prob_head_*//')"
[ "${FORCE_MARKER}" = 1 ] && TAG="${TAG}-fm"
# IN THE NAME, like the variant. ask x variant is a 2x2 and all four cells
# are one checkpoint on one events file; without this, two of them collide.
[ "${ASK}" != price ] && TAG="${TAG}-ask${ASK}"
# IN THE NAME, for the same reason. How many articles the prompt carries is a
# MEASURED dimension, not a setting: the prior is pinned at the price bar
# before the FIRST article while the default 8 then show the model everything
# for the next 6 hours (median last article t0+2.3h, 41% beyond 3h), so "only
# the trigger article" and "the whole burst" are two results on one
# checkpoint and that pair is the measurement. Without this they share a TAG.
[ "${MAX_NEWS}" != 8 ] && TAG="${TAG}-news${MAX_NEWS}"
# IN THE NAME, and this one matters most. ORACLE=1 puts the SIGN OF THE
# ANSWER in the prompt: it is a magnitude diagnostic and nothing from it is a
# benchmark number. A directory name is the last line of defence against such
# a run being read later as a clean one.
ORACLE="${ORACLE:-0}"
[ "${ORACLE}" = 1 ] && TAG="${TAG}-ORACLEDIR"
# IN THE NAME. The events file is the other measured dimension and it was
# missing: job 318863 (h6 moved cut) and job 319778 (h72 moved005, a set
# sharing ZERO clusters with it) wrote into one directory, distinguished only
# by the job id. Two evaluations of one checkpoint on two different corpora
# are two results, and the directory has to say which is which.
_EV="$(basename "${EVENTS}" .jsonl)"
_EV="${_EV#split_scaled_}"
case "${_EV}" in
  # the default SPLIT already appears via MODEL_REL's training tag; anything
  # else is named explicitly.
  "") : ;;
  *) TAG="${TAG}-ev${_EV}" ;;
esac
# IN THE NAME when it is not the default. vllm 0.8.4 and 0.33.0 are different
# samplers and different kernels, so one checkpoint scored under both is two
# results -- and the eval tier is the condition every number in notes/ was
# measured under, so it keeps the bare name.
TAG="${TAG}-label"
# Results go to LOG_DIR, which is OUTSIDE the synced repo. Writing them to
# ${REPO} is how job 294768's per-row JSON was lost: the repo tree is kept in
# step with `rsync -az --delete`, which removes anything not present locally,
# and the next sync deleted the file minutes after it was written. The
# slurm-*.out log survived only because it matches an --exclude.
LOG_DIR="${LAB}/runs/eval-market/${TAG}-${ARM}/${SLURM_JOB_ID:-local}"
mkdir -p "${LOG_DIR}"

# Instrumented because every GPU launcher here is. An eval that sits at 0%
# for twenty minutes staging a 16G model looks identical in sacct to one
# that is working, and tests/test_gpu_jobs_are_measured.py is enforced by
# the RL preflight gate -- an unmeasured launcher takes down every RL job
# (job 288848, "FATAL: unit tests", two minutes in).
# PYTHIA_DIR, not _PT_LIB: _PT_LIB is set by each CALLER (slurm_eval.sh and
# slurm_merge_ckpt.sh each assign it), not by paths.sh, and this script
# follows slurm_eval_belief.sh's header which uses PYTHIA_DIR. Under
# `set -u` the wrong name is fatal, which is how job 294762 died at this
# line after staging 16G.
source "${PYTHIA_DIR}/lib/gpu_util.sh"
util_start "${LOG_DIR}"

FROM_ARG=""
if [ -n "${FROM_COMPLETIONS}" ]; then
    pt_stage_file "${FROM_COMPLETIONS}" || {
        echo "FATAL: could not stage ${FROM_COMPLETIONS}" >&2; exit 1; }
    FROM_ARG="--from-completions ${LAB}/${FROM_COMPLETIONS}"
    echo "re-scoring  ${FROM_COMPLETIONS}"
fi

# PUSH ON EVERY EXIT PATH, including the wall clock.
#
# Jobs 297366/297367 ran 4h20 of a 5h limit with no progress output and no
# partial save, so a kill would have discarded every completion -- on
# node-local scratch, which pam_slurm_adopt makes unreachable the moment the
# job ends. The harness now checkpoints as it goes; this is the other half,
# because a checkpoint that never leaves the node is not a checkpoint.
_PT_PUSHED=0
pt_push_results() {
    local rc=$?
    [ "${_PT_PUSHED}" = 1 ] && return "${rc}"
    _PT_PUSHED=1
    pt_push "runs/eval-market/${TAG}-${ARM}" || true
    return "${rc}"
}
# pt_on_exit rather than a bare EXIT trap. This script had the ORDER right
# -- it traps after util_start -- which meant it clobbered util_stop instead
# and left a stray nvidia-smi for the next job on the node. The registry
# composes, so both run.
pt_on_exit pt_push_results
# USR1 arrives 10 minutes before the wall (--signal above). Exiting 143 runs
# the EXIT trap, which is where pt_push_results now lives, so the partial
# that --resume-from can continue still reaches the durable tier.
trap 'echo "USR1: wall clock approaching, pushing partial" >&2; exit 143' USR1

"${PY}" scripts/eval_market_update.py \
    --model "${MODEL}" --arm "${ARM}" \
    --events "${EVENTS}" ${FROM_ARG} ${HEAD_FILE:+--head-file "${HEAD_FILE}"} \
    $([ "${FORCE_MARKER}" = 1 ] && echo --force-marker) \
    ${DUMP_STATES:+--dump-states "${DUMP_STATES}" --dump-layers "${DUMP_LAYERS:?DUMP_STATES needs DUMP_LAYERS}"} \
    --prompt-variant "${PROMPT_VARIANT}" --ask "${ASK}" \
    ${HELD_OUT_AGAINST:+--held-out-against "${HELD_OUT_AGAINST}"} \
    --n "${N}" --max-news "${MAX_NEWS}" --body-chars "${BODY_CHARS}" \
    ${ORACLE:+$([ "${ORACLE}" = 1 ] && echo --oracle-direction)} \
    --samples "${SAMPLES}" --temperature "${TEMPERATURE}" \
    --backend "${BACKEND}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --max-model-len "${MAX_MODEL_LEN}" --gpu-frac "${GPU_FRAC}" \
    --out "${LOG_DIR}/eval_market_${TAG}_${ARM}_${SLURM_JOB_ID:-local}.json" \
    2>&1 | tee "${LOG_DIR}/eval.log" &
PID=$!
util_wait "${PID}" && RC=0 || RC=$?

util_report

# PUSH THE RESULTS. LOG_DIR is on /hpc_temp, which is NODE-LOCAL: the login
# node cannot read it, ssh to a compute node is refused by pam_slurm_adopt
# once the job ends, and the tier is purged within 14 days. Jobs 294809 and
# 294810 wrote their per-row completions there and the files became
# unreachable the moment they finished -- 2.5 GPU-hours whose summary tables
# survived only because slurm-*.out lives on /home.
#
# This is the over-correction from the previous fix: results were moved OUT
# of the synced repo because `rsync -az --delete` had deleted them, and
# landed somewhere that cannot be read at all. The durable tier on bll01 is
# the place that is neither.
pt_push_results

exit "${RC}"
