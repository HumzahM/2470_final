#!/bin/bash
#SBATCH --account=pi-bll
#SBATCH --partition=short_hopper
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=1024G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-06:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --job-name=pt-rl09
#SBATCH --output=slurm-rl09-%j.out
#
# GRPO on one gold fold, either arm, VeRL 0.9.1 stack.
#
# BOTH ARMS. The marker arm's reward comes from its head (see ARM below and
# src/prob_token/verl09_marker.py), never from its text.
#
# THE REWARD IS THE METRIC: prob_token.gold_reward.compute_score,
# -KL(p_after || p) with the eval's clamp and parser. Set at
# reward.custom_reward_function -- the key 0.9.1's reward.py reads. The
# legacy top-level custom_reward_function is copied there only inside the
# experimental reward loop, so setting that one instead would make the reward
# depend on which code path ran.
#
# HELD OUT: the run trains on the fold's training clusters only
# (rl_baseline.parquet) and never validates on the held-out fold. By default no
# checkpoint is SELECTED on anything; the last step is the result. With
# VAL_SELECT=1 (forecasting) the checkpoint is chosen on the val questions
# (eval_val.jsonl), never on the held-out ones. Either way the result is scored
# afterwards by the eval on eval_heldout.jsonl.
#
# Starts from THIS FOLD's SFT checkpoint, so no stage of the fold's model ever
# saw its held-out rows.
set -uo pipefail
PYTHIA_DIR="${PT_REPO:-${HOME}/prob-token}/pythia"
# shellcheck source=/dev/null
. "${PYTHIA_DIR}/lib/paths.sh"
# shellcheck source=/dev/null
source "${PYTHIA_DIR}/lib/gpu_util.sh"

BASE="${BASE:?set BASE=Qwen3-8B|Llama-3.1-8B-Instruct|gpt-oss-20b|phi-4}"
ARM="${ARM:-baseline}"
FOLD="${FOLD:?set FOLD=0..4}"
SEED="${SEED:-1}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-6}"
ROLLOUT_N="${ROLLOUT_N:-8}"
# Prompts per step. ~230 training prompts a fold, so 16 is ~14 steps an epoch.
TRAIN_BSZ="${TRAIN_BSZ:-16}"
KL_COEF="${KL_COEF:-0.001}"
MAX_PROMPT="${MAX_PROMPT:-6144}"
MAX_RESPONSE="${MAX_RESPONSE:-8192}"
ROLLOUT_TP="${ROLLOUT_TP:-1}"
ROLLOUT_MEM="${ROLLOUT_MEM:-0.5}"
# Qwen3.8's linear-attention state: one block per live sequence, and the
# default 1024 does not fit (bootstrap 324418). Harmless for the others.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
# 26-27B: submit with --gres=gpu:8 --cpus-per-task=64 --mem=1800G, ROLLOUT_TP=4
# (52 GB of bf16 weights does not fit one card's rollout share) and
# ACTOR_OFFLOAD=1, which parks the actor's params and Adam state, and the
# reference's params, on the host while vLLM generates. Adam still comes back
# to the GPU for the step, which is why 4 cards cannot hold these models
# (gemma SFT on 4x80GB: ~104 GB/card).
# Log-probs without materialising logits (actor, ref, old-log-prob passes).
# The 27B at 18k tokens x 248k vocab OOMs in log_softmax otherwise; see
# slurm_sft_verl09.sh FUSED_KERNELS. The 27B also needs --gres=gpu:h200:8:
# its SFT peaked at 77 GB/card with offload AND fused kernels (325372).
FUSED_KERNELS="${FUSED_KERNELS:-False}"
case "${FUSED_KERNELS}" in True|False) ;; *) echo "FATAL: FUSED_KERNELS must be True or False" >&2; exit 1 ;; esac
ACTOR_OFFLOAD="${ACTOR_OFFLOAD:-0}"
case "${ACTOR_OFFLOAD}" in 0) OFFLOAD=False ;; 1) OFFLOAD=True ;;
    *) echo "FATAL: ACTOR_OFFLOAD must be 0 or 1" >&2; exit 1 ;; esac
# MUST BE POSITIVE. VeRL 0.9.1's ray_trainer saves only when save_freq > 0
# -- `if save_freq > 0 and (is_last_step or step % save_freq == 0)` -- so -1
# means NEVER, not "last step only" as in its SFT trainer. The canary
# (324719) trained all 39 steps and wrote nothing. 20 saves once mid-run and
# again at the last step, so a late kill still leaves a model.
# THE MODEL STAYS ON THE NODE (2026-11-20). Pushing the 102 GB fp32 RL model
# to bll01 idled all 8 cards ~7 min per fold (332146), and the separate eval
# job then staged it back. Instead the fold's held-out eval runs HERE, on the
# local copy, and only results/logs go to bll01. PUSH_MODEL=1 keeps the old
# behaviour (needed before any later job wants these weights).
PUSH_MODEL="${PUSH_MODEL:-0}"
KEEP_MODEL="${KEEP_MODEL:-${PUSH_MODEL}}"
EVAL="${EVAL:-1}"
# TOTAL_STEPS: stop after this many steps (trainer.total_training_steps);
# empty = the epochs decide. For canaries -- pair with a distinct SEED so the
# short run never shares a tag with a real one.
TOTAL_STEPS="${TOTAL_STEPS:-}"
case "${TOTAL_STEPS}" in ''|[1-9]|[1-9][0-9]*) ;; *) echo "FATAL: TOTAL_STEPS must be empty or a positive integer" >&2; exit 1 ;; esac
_STEPS_ARGS=()
[ -n "${TOTAL_STEPS}" ] && _STEPS_ARGS=(trainer.total_training_steps="${TOTAL_STEPS}")
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-16384}"
EVAL_MAX_MODEL_LEN="${EVAL_MAX_MODEL_LEN:-24576}"
EVAL_GPU_FRAC="${EVAL_GPU_FRAC:-0.92}"
SAVE_FREQ="${SAVE_FREQ:-20}"
# VAL_SELECT=1: the result is the saved checkpoint with the best VALIDATION
# Brier, not the last step. Every checkpoint (one per SAVE_FREQ steps, plus the
# last) is scored on VAL_EVENTS -- questions the run never trains on -- and the
# rest are deleted; the held-out eval then scores only the selected one. The
# held-out (test) questions are never read before that. Forecasting only
# (TASK=metaculus): on a 0/1 target, RL past ~one pass over the questions fits
# the training outcomes (text RL on the market set: confident NO, test Brier
# 0.222 -> 0.254), and the old Metaculus runs peaked at step 10 of 40.
VAL_SELECT="${VAL_SELECT:-0}"
case "${VAL_SELECT}" in 0|1) ;; *) echo "FATAL: VAL_SELECT must be 0 or 1" >&2; exit 1 ;; esac
case "${SAVE_FREQ}" in ''|*[!0-9]*|0) echo "FATAL: SAVE_FREQ must be a positive integer" >&2; exit 1 ;; esac

# THE MARKER ARM is rewarded from its head, not its text: prob_token.
# verl09_marker (loaded as model.external_lib, active with
# PT_MARKER_READOUT=1) reads the frozen SFT head at the state predicting the
# last <|prob|> during the actor's old-log-prob pass and rewrites rm_scores
# before advantages. The run REFUSES to publish a model whose log does not
# show that reward was used (marker/emit_rate), because a silently missing
# patch would train the marker arm on its prose and call it the native channel.
case "${ARM}" in
    baseline) MARKER=0 ;;
    prob_marker) MARKER=1 ;;
    *) echo "FATAL: ARM must be baseline or prob_marker, got '${ARM}'" >&2; exit 1 ;;
esac
case "${FOLD}" in 0|1|2|3|4) ;; *) echo "FATAL: FOLD must be 0..4" >&2; exit 1 ;; esac

# PROB_HEAD_FILE: which fitted head in the SFT dir rewards the marker arm
# (verl09_marker reads it) and is read by the in-job eval. Default
# prob_head.pt; the SFT study's winner is prob_head_all8truth.pt. A non-default
# head is in the run tag, so the two never share an output dir.
PROB_HEAD_FILE="${PROB_HEAD_FILE:-prob_head.pt}"
case "${PROB_HEAD_FILE}" in prob_head*.pt) ;; *) echo "FATAL: PROB_HEAD_FILE must be a prob_head*.pt name" >&2; exit 1 ;; esac
export PROB_HEAD_FILE
_HTAG=""
[ "${PROB_HEAD_FILE}" != prob_head.pt ] && _HTAG="-h$(basename "${PROB_HEAD_FILE}" .pt | sed 's/^prob_head_*//')"
# SFT_VARIANT: which SFT backbone to start from (slurm_sft_verl09.sh VARIANT,
# e.g. -ans = answer-only, -rand8 = random chain). In the tag, so runs from
# different starts never share a dir.
SFT_VARIANT="${SFT_VARIANT:-}"
case "${SFT_VARIANT}" in ''|-[A-Za-z0-9._]*) ;; *) echo "FATAL: SFT_VARIANT must be empty or start with '-'" >&2; exit 1 ;; esac
# THE PROB-TOKEN TRAINING SIGNALS (prob_token.pt_rl_signals): GRPO alone uses
# the head's value as a scalar reward, exactly as text uses its digits.
#   PT_PATHWISE_COEF  lambda on KL(p_after || head(h)) backpropagated through
#                     the backbone at the marker: the exact pathwise half of
#                     the reward's gradient that GRPO drops. 0 = off.
#   PT_PG_COEF        scale on VeRL's whole ppo loss (policy gradient and the
#                     reference KL); 0 with lambda > 0 = pathwise only.
#   SCALE (canary 341680, run 341682): the pathwise gradient is ~50x the
#   policy gradient at lambda=1 and every rollout pushes h along the SAME
#   head direction, so Adam's per-parameter step lands coherently on one
#   logit: lambda=0.1 moved the mean readout 0.56 -> 0.07 in one update.
#   Keep lambda ~0.003-0.01 with GRPO; pathwise-only needs a far lower LR
#   (lambda does nothing there -- Adam divides it out).
#   PT_PATHWISE_NORM  seq (default) = the marker's KL weighs one SEQUENCE, as
#                     above; token = it weighs one response TOKEN of the same
#                     token-mean policy loss -- what each written answer token
#                     of the text arm gets. Use coef 1 there: no free scale
#                     (it equals seq lambda ~1/mean_len, ~5e-4, near the stable
#                     3e-4). With PT_REFIT=1 the term differentiates through
#                     the step's refit head, the one that set the reward.
#   PT_DENSE_BETA     beta on per-segment credit from the head read after each
#                     newline (adv_estimator=pt_grpo_dense). 0 = plain GRPO.
#   PT_FORCE_MARKER   1 = every rollout ends at <|prob|>: sampling stops at
#                     <probability> (or 16 tokens before MAX_RESPONSE) and the
#                     marker (plus "</think>\n\n<probability>" if missing) is
#                     appended unmasked-from-the-sequence, masked-from-the-loss.
#                     The in-job eval forces it the same way (FORCE_MARKER).
#   PT_REFIT          1 = re-solve the head EVERY step on the current weights'
#                     states (prob_token.pt_refit: KL fit, shrunk to the SFT
#                     head, scored out-of-fold). The published model carries
#                     the refit matching its checkpoint as prob_head_refit.pt,
#                     and the eval reads that.
PT_FORCE_MARKER="${PT_FORCE_MARKER:-0}"
PT_REFIT="${PT_REFIT:-0}"
for _v in PT_FORCE_MARKER PT_REFIT; do
    case "${!_v}" in 0|1) ;; *) echo "FATAL: ${_v} must be 0 or 1" >&2; exit 1 ;; esac
done
PT_PATHWISE_COEF="${PT_PATHWISE_COEF:-0}"
PT_PG_COEF="${PT_PG_COEF:-1}"
PT_DENSE_BETA="${PT_DENSE_BETA:-0}"
PT_PATHWISE_NORM="${PT_PATHWISE_NORM:-seq}"
# PT_PATHWISE_CENTER=1: centre the pathwise residual over the batch (needs
# PT_REFIT; the refit's intercept owns the mean). Tag: -pwtc<coef>.
PT_PATHWISE_CENTER="${PT_PATHWISE_CENTER:-0}"
case "${PT_PATHWISE_CENTER}" in 0|1) ;; *) echo "FATAL: PT_PATHWISE_CENTER must be 0 or 1" >&2; exit 1 ;; esac
if [ "${PT_PATHWISE_CENTER}" = 1 ] && [ "${PT_REFIT:-0}" != 1 ]; then
    echo "FATAL: PT_PATHWISE_CENTER=1 needs PT_REFIT=1" >&2; exit 1
fi
# PT_HEAD_PG: the sampled head (verl09_marker.head_pg_coef): the marker's
# number is z ~ N(refit logit, PT_HEAD_SIGMA^2), the reward scores sigmoid(z)
# and the actor gets GRPO's clipped surrogate on its log-density, one token's
# weight per marker. Needs PT_REFIT=1 and PT_FORCE_MARKER=1. Tag: -hpg<c>s<sigma>.
PT_HEAD_PG="${PT_HEAD_PG:-0}"
PT_HEAD_SIGMA="${PT_HEAD_SIGMA:-0.5}"
PT_HEAD_CLIP="${PT_HEAD_CLIP:-0.2}"
PT_HEAD_SEED="${SEED}"
# PT_HEAD_PG_CENTER=1: centre the per-row push over the batch (the refit's
# intercept owns the mean shift). Tag: -hpgc<c>s<sigma>.
PT_HEAD_PG_CENTER="${PT_HEAD_PG_CENTER:-0}"
case "${PT_HEAD_PG_CENTER}" in 0|1) ;; *) echo "FATAL: PT_HEAD_PG_CENTER must be 0 or 1" >&2; exit 1 ;; esac
case "${PT_PATHWISE_NORM}" in seq|token) ;; *) echo "FATAL: PT_PATHWISE_NORM must be seq or token" >&2; exit 1 ;; esac
for _v in PT_PATHWISE_COEF PT_PG_COEF PT_DENSE_BETA PT_HEAD_PG PT_HEAD_SIGMA PT_HEAD_CLIP; do
    [[ "${!_v}" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "FATAL: ${_v} must be a non-negative number" >&2; exit 1; }
done
_nz() { awk -v x="$1" 'BEGIN { exit !(x + 0 != 0) }'; }
_STAG=""
_nz "${PT_PATHWISE_COEF}" && _STAG="${_STAG}-pw$( [ "${PT_PATHWISE_NORM}" = token ] && echo t )$( [ "${PT_PATHWISE_CENTER}" = 1 ] && echo c )${PT_PATHWISE_COEF}"
awk -v x="${PT_PG_COEF}" 'BEGIN { exit !(x + 0 != 1) }' && _STAG="${_STAG}-pg${PT_PG_COEF}"
_nz "${PT_DENSE_BETA}" && _STAG="${_STAG}-db${PT_DENSE_BETA}"
if _nz "${PT_HEAD_PG}"; then
    if [ "${PT_REFIT}" != 1 ] || [ "${PT_FORCE_MARKER}" != 1 ]; then
        echo "FATAL: PT_HEAD_PG needs PT_REFIT=1 and PT_FORCE_MARKER=1" >&2; exit 1
    fi
    _STAG="${_STAG}-hpg$( [ "${PT_HEAD_PG_CENTER}" = 1 ] && echo c )${PT_HEAD_PG}s${PT_HEAD_SIGMA}"
fi
[ "${PT_FORCE_MARKER}" = 1 ] && _STAG="${_STAG}-fm"
# -rfc: the refit folds by cluster_id (the -rf runs 342250-4 folded by per-step uid)
[ "${PT_REFIT}" = 1 ] && _STAG="${_STAG}-rfc"
# A non-default LR is in the tag: Adam's step is scale-free, so with the
# pathwise term the LR, not lambda, sets how far one step moves the readout.
[ "${LR}" != 1e-6 ] && _STAG="${_STAG}-lr${LR}"
if [ -n "${_STAG}" ] && [ "${ARM}" != prob_marker ]; then
    echo "FATAL: PT_PATHWISE_COEF / PT_PG_COEF / PT_DENSE_BETA need ARM=prob_marker" >&2; exit 1
fi
if ! _nz "${PT_PG_COEF}" && ! _nz "${PT_PATHWISE_COEF}"; then
    echo "FATAL: PT_PG_COEF=0 with no pathwise term trains nothing" >&2; exit 1
fi
ADV_EST=grpo
_nz "${PT_DENSE_BETA}" && ADV_EST=pt_grpo_dense
export PT_PATHWISE_COEF PT_PATHWISE_NORM PT_PATHWISE_CENTER PT_PG_COEF PT_DENSE_BETA PT_FORCE_MARKER PT_REFIT
export PT_STOP_AFTER_THINK="${PT_STOP_AFTER_THINK:-1}"
export PT_BAN_MARKER="${PT_BAN_MARKER:-1}"
export PT_HEAD_PG PT_HEAD_SIGMA PT_HEAD_CLIP PT_HEAD_SEED PT_HEAD_PG_CENTER
TAG="${BASE}-${ARM}-fold${FOLD}${SFT_VARIANT}${_HTAG}${_STAG}-s${SEED}"
INIT_REL="models/verl09/sft/${BASE}-${ARM}-fold${FOLD}${SFT_VARIANT}"
# RL_FROM_BASE=1 (the minimal design, 2026-12-13): the text arm starts from the
# UNTRAINED model -- no SFT -- so its starting point is the "Untrained" column.
# Text arm only (the marker arm needs the surgery and a head); SFT_VARIANT
# must name the start so these runs never share a dir with SFT-started ones.
RL_FROM_BASE="${RL_FROM_BASE:-0}"
case "${RL_FROM_BASE}" in
    0) ;;
    1) [ "${ARM}" = baseline ] || { echo "FATAL: RL_FROM_BASE=1 is for ARM=baseline" >&2; exit 1; }
       [ -n "${SFT_VARIANT}" ] || { echo "FATAL: RL_FROM_BASE=1 needs an SFT_VARIANT naming the start (e.g. -nosft)" >&2; exit 1; }
       INIT_REL="models/${BASE}" ;;
    *) echo "FATAL: RL_FROM_BASE must be 0 or 1" >&2; exit 1 ;;
esac
# DATA_ROOT: data/gold_folds (belief updating) or data/binary_folds
# (forecasting, whose SFT_VARIANT then carries -bin so the names differ).
DATA_ROOT="${DATA_ROOT:-data/gold_folds}"
DATA_REL="${DATA_ROOT}/${BASE}/fold${FOLD}"
OUT_REL="models/verl09/rl/${TAG}"

pt_require_lab || exit 1
N_GPUS="$(pt_gpu_count)"
pt_require_gpus "${N_GPUS}" || exit 1
echo "host         $(hostname -s)  gpus ${N_GPUS}"
echo "run          ${TAG}"
echo "init         ${INIT_REL}"
echo "signals      adv=${ADV_EST} pathwise=${PT_PATHWISE_COEF}/${PT_PATHWISE_NORM} pg=${PT_PG_COEF} dense=${PT_DENSE_BETA} force=${PT_FORCE_MARKER} refit=${PT_REFIT} after_think=${PT_STOP_AFTER_THINK} ban_marker=${PT_BAN_MARKER} headpg=${PT_HEAD_PG}/s${PT_HEAD_SIGMA}/c${PT_HEAD_CLIP}"
echo "grpo         n ${ROLLOUT_N} bsz ${TRAIN_BSZ} lr ${LR} kl ${KL_COEF} epochs ${EPOCHS}"
echo "placement    rollout tp ${ROLLOUT_TP} mem ${ROLLOUT_MEM}  actor offload ${OFFLOAD}  fused ${FUSED_KERNELS}  resp ${MAX_RESPONSE}  lock ${VERL09_LOCK:-default}"

if [ ! -f "${LAB}/${INIT_REL}/config.json" ]; then
    pt_stage "${INIT_REL}" || { echo "FATAL: could not stage ${INIT_REL}" >&2; exit 1; }
fi
# Processor configs vLLM's rollout needs for gemma-4 / Qwen3.8, which were
# added to durable marker dirs after some nodes had staged them (see
# slurm_eval_market.sh). Fetched only when missing.
# The reward head too: a node may hold this SFT dir from before the head was fitted.
[ "${MARKER}" = 1 ] && [ ! -f "${LAB}/${INIT_REL}/${PROB_HEAD_FILE}" ] \
    && pt_stage_file "${INIT_REL}/${PROB_HEAD_FILE}" >/dev/null 2>&1
for _pf in processor_config.json preprocessor_config.json video_preprocessor_config.json; do
    if [ ! -f "${LAB}/${INIT_REL}/${_pf}" ]; then
        pt_stage_file "${INIT_REL}/${_pf}" >/dev/null 2>&1 || true
    fi
done
_stage=("rl_${ARM}.parquet" manifest.json eval_heldout.jsonl)
[ "${VAL_SELECT}" = 1 ] && [ -z "${VAL_EVENTS:-}" ] && _stage+=(eval_val.jsonl)
for f in "${_stage[@]}"; do
    pt_stage_file "${DATA_REL}/${f}" || { echo "FATAL: could not stage ${DATA_REL}/${f}" >&2; exit 1; }
done
# The checkpoint selection's val set is checked HERE, before training: job
# 360163 trained 3 hours and then died on a val file that was never staged.
if [ "${VAL_SELECT}" = 1 ]; then
    VAL_EVENTS="${VAL_EVENTS:-${LAB}/${DATA_REL}/eval_val.jsonl}"
    [ -s "${VAL_EVENTS}" ] || { echo "FATAL: VAL_SELECT=1 but no ${VAL_EVENTS}" >&2; exit 1; }
fi

pt_ensure_verl09_venv || exit 1
PY="${VERL09_VENV}/bin/python"
echo "interpreter  ${PY} ($("${PY}" -V 2>&1))"
# Two RL jobs on one node shared VeRL's weight-sync sockets (Ray's job id is
# 01000000 in every job) and crashed each other; see scripts/patch_verl09_zmq.py.
"${PY}" "${REPO}/scripts/patch_verl09_zmq.py" "$("${PY}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    || { echo "FATAL: could not make the weight-sync socket per-job" >&2; exit 1; }

export HF_HOME="${LAB}/hf-cache"
export HF_HUB_OFFLINE=1
if [ "${MARKER}" = 1 ]; then
    [ -f "${LAB}/${INIT_REL}/${PROB_HEAD_FILE}" ] || {
        echo "FATAL: no ${PROB_HEAD_FILE} in ${INIT_REL}; the marker arm has no readout" >&2; exit 1; }
    echo "reward head  ${PROB_HEAD_FILE}"
    export PT_MARKER_READOUT=1
    MARKER_ARGS=(actor_rollout_ref.model.external_lib=prob_token.verl09_marker)
else
    MARKER_ARGS=()
fi
MODEL_PATH="${LAB}/${INIT_REL}"
# BF16 GPT-OSS IN THE ROLLOUT. vLLM 0.24's unquantized gpt-oss loader misses
# the experts' routed_experts rename, so the first weight sync raised KeyError
# and the job hung with no output (347460, 347473-77). prob_token.vllm_gpt_oss_reload
# applies the rename in every vLLM process. The eval runs vLLM 0.33 and needs none of this.
if grep -q '"model_type": *"gpt_oss"' "${LAB}/${INIT_REL}/config.json" 2>/dev/null; then
    _PLUG="${LAB}/scratch/vllm-plugin-${SLURM_JOB_ID:-local}"
    mkdir -p "${_PLUG}/prob_token_vllm-0.dist-info"
    printf 'Metadata-Version: 2.1\nName: prob-token-vllm\nVersion: 0\n' \
        > "${_PLUG}/prob_token_vllm-0.dist-info/METADATA"
    printf '[vllm.general_plugins]\ngpt_oss_reload = prob_token.vllm_gpt_oss_reload:register\n' \
        > "${_PLUG}/prob_token_vllm-0.dist-info/entry_points.txt"
    export PT_VLLM_PLUGIN_DIR="${_PLUG}"
    echo "rollout      bf16 gpt-oss: vLLM plugin prob_token.vllm_gpt_oss_reload"
fi
# prob_token must import inside Ray's workers, where the reward runs.
export PYTHONPATH="${PT_VLLM_PLUGIN_DIR:+${PT_VLLM_PLUGIN_DIR}:}${REPO}/src:${REPO}/scripts:${PYTHONPATH:-}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_CACHE_ROOT="${LAB}/.cache/vllm-${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="${LAB}/.cache/inductor-${SLURM_JOB_ID:-local}"
export TRITON_CACHE_DIR="${LAB}/.cache/triton-${SLURM_JOB_ID:-local}"
mkdir -p "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

LOG_DIR="${LAB}/runs/rl09/${TAG}/${SLURM_JOB_ID:-local}"
export PT_REFIT_DIR="${LOG_DIR}/refit_heads"
CKPT="${LOG_DIR}/ckpt"
mkdir -p "${LOG_DIR}"
util_start "${LOG_DIR}"

_PT_PUSHED=0
pt_push_logs() {
    local rc=$?
    [ "${_PT_PUSHED}" = 1 ] && return "${rc}"
    _PT_PUSHED=1
    rm -rf "${CKPT}" 2>/dev/null
    pt_push "runs/rl09/${TAG}" || true
    return "${rc}"
}
pt_on_exit pt_push_logs
# PUBLISH the newest COMPLETE checkpoint -- the one VeRL's tracker names, so a
# save in progress is never copied half-written. $1 suffixes the output
# (empty on success, -partial-step<N> at the wall clock).
publish() {   # $1 = suffix, $2 = 1 to push regardless of PUSH_MODEL, $3 = step (default: newest)
    local suffix="$1" push="${2:-${PUSH_MODEL}}" step="${3:-}" hf out
    [ -n "${step}" ] || step="$(cat "${CKPT}/latest_checkpointed_iteration.txt" 2>/dev/null)"
    hf="${CKPT}/global_step_${step}/actor/huggingface"
    if [ -z "${step}" ] || ! ls "${hf}"/*.safetensors >/dev/null 2>&1; then
        echo "FATAL: no complete HF actor under ${CKPT}" >&2; return 1
    fi
    if [ "${MARKER}" = 1 ]; then
        grep -q "marker/emit_rate" "${LOG_DIR}/rl.log" || {
            echo "FATAL: no marker/emit_rate in the log -- the head reward never ran;" >&2
            echo "  this model was trained on the text reward and is not the marker arm" >&2
            return 1; }
        if _nz "${PT_PATHWISE_COEF}" && ! grep -q "pathwise/loss" "${LOG_DIR}/rl.log"; then
            echo "FATAL: PT_PATHWISE_COEF=${PT_PATHWISE_COEF} but no pathwise/loss in the log" >&2; return 1
        fi
        if _nz "${PT_DENSE_BETA}" && ! grep -q "marker/probe_segments" "${LOG_DIR}/rl.log"; then
            echo "FATAL: PT_DENSE_BETA=${PT_DENSE_BETA} but no marker/probe_segments in the log" >&2; return 1
        fi
        if [ "${PT_FORCE_MARKER}" = 1 ] && ! grep -q "marker/forced_budget" "${LOG_DIR}/rl.log"; then
            echo "FATAL: PT_FORCE_MARKER=1 but no marker/forced_* in the log" >&2; return 1
        fi
        # The eval must read the SAME frozen head the reward did.
        for f in "${LAB}/${INIT_REL}"/prob_head*.pt "${LAB}/${INIT_REL}"/*.json; do
            [ -e "${hf}/$(basename "${f}")" ] || cp "${f}" "${hf}/"
        done
        if [ "${PT_REFIT}" = 1 ]; then
            # The refit fit on the states of THIS checkpoint's weights (w<step>),
            # else the newest one before it (the last step's update has no
            # later rollout to read it from).
            local rf="" k
            for k in $(seq "${step}" -1 0); do
                [ -f "${PT_REFIT_DIR}/prob_head_refit_w${k}.pt" ] && { rf="${PT_REFIT_DIR}/prob_head_refit_w${k}.pt"; break; }
            done
            [ -n "${rf}" ] || { echo "FATAL: PT_REFIT=1 but no refit head <= step ${step}" >&2; return 1; }
            cp "${rf}" "${hf}/prob_head_refit.pt"
            echo "refit head   $(basename "${rf}") -> prob_head_refit.pt"
        fi
    fi
    [ "${suffix}" = "-partial" ] && suffix="-partial-step${step}"
    out="${OUT_REL}${suffix}"
    mkdir -p "$(dirname "${LAB}/${out}")"
    rm -rf "${LAB:?}/${out}"
    mv "${hf}" "${LAB}/${out}" || return 1
    "${PY}" "${REPO}/scripts/cast_bf16.py" "${LAB}/${out}" || { echo "FATAL: bf16 cast failed" >&2; return 1; }
    if [ "${push}" = 1 ]; then
        pt_push "${out}" || { echo "FATAL: push failed" >&2; return 1; }
    fi
    PUBLISHED="${out}"
    echo "RL09 PASS ${out}"
}
# AT THE WALL CLOCK, publish what exists. Without this a run that does not
# finish loses every checkpoint it saved: the exit trap deletes ckpt/. The
# 27B at 9 min/step was headed exactly there (325503).
trap 'echo "USR1: wall clock approaching; publishing the last checkpoint" >&2; publish -partial 1; exit 143' USR1

cd "${REPO}"
"${PY}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator="${ADV_EST}" \
    data.train_files="${LAB}/${DATA_REL}/rl_${ARM}.parquet" \
    data.val_files="${LAB}/${DATA_REL}/rl_${ARM}.parquet" \
    data.prompt_key=prompt \
    data.max_prompt_length="${MAX_PROMPT}" \
    data.max_response_length="${MAX_RESPONSE}" \
    data.train_batch_size="${TRAIN_BSZ}" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.seed="${SEED}" \
    data.dataloader_num_workers=2 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=False \
    +actor_rollout_ref.model.override_config.attn_implementation="$(pt_attn_impl "${MODEL_PATH}")" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_fused_kernels="${FUSED_KERNELS}" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BSZ}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
    actor_rollout_ref.actor.fsdp_config.param_offload="${OFFLOAD}" \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OFFLOAD}" \
    actor_rollout_ref.ref.fsdp_config.param_offload="${OFFLOAD}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_MEM}" \
    actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.gdn_prefill_backend=triton \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    reward.custom_reward_function.path="${REPO}/src/prob_token/gold_reward.py" \
    reward.custom_reward_function.name=compute_score \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes=1 \
    trainer.total_epochs="${EPOCHS}" \
    "${_STEPS_ARGS[@]}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    trainer.logger='[console]' \
    trainer.project_name=gold-rl \
    trainer.experiment_name="${TAG}" \
    trainer.default_local_dir="${CKPT}" \
    actor_rollout_ref.actor.checkpoint.save_contents='[hf_model]' \
    "${MARKER_ARGS[@]}" \
    2>&1 | tee "${LOG_DIR}/rl.log" &
PID=$!
util_wait "${PID}" && RC=0 || RC=$?
util_report
[ "${RC}" -ne 0 ] && { echo "FATAL: GRPO exited ${RC}" >&2; exit "${RC}"; }

# The eval this run's model gets, on any events file: the held-out one at the
# end, and (VAL_SELECT=1) the val one for every checkpoint first. One function
# so the selection reads the model exactly the way the result does.
eval_model() {   # $1 = MODEL_REL, $2 = events file, $3 = DUMP_STATES, $4 = DUMP_LAYERS (may be empty)
    ARM="${ARM}" GPU_FRAC="${EVAL_GPU_FRAC}" \
        MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS}" MAX_MODEL_LEN="${EVAL_MAX_MODEL_LEN}" \
        MODEL_REL="$1" EVENTS="$2" \
        HELD_OUT_AGAINST= CUDA_VISIBLE_DEVICES=0 \
        HEAD_FILE="$( if [ "${PT_REFIT}" = 1 ]; then echo prob_head_refit.pt; elif [ "${MARKER}" = 1 ] && [ "${PROB_HEAD_FILE}" != prob_head.pt ]; then echo "${PROB_HEAD_FILE}"; fi )" \
        FORCE_MARKER="${PT_FORCE_MARKER}" \
        DUMP_STATES="${3:-}" DUMP_LAYERS="${4:-}" \
        PYTHONPATH="${PYTHONPATH#"${PT_VLLM_PLUGIN_DIR:-}:"}" \
        bash "${PYTHIA_DIR}/slurm_eval_market.sh"
}

if [ "${VAL_SELECT}" = 1 ]; then
    VAL_EVENTS="${VAL_EVENTS:-${LAB}/${DATA_REL}/eval_val.jsonl}"
    [ -s "${VAL_EVENTS}" ] || { echo "FATAL: VAL_SELECT=1 but no ${VAL_EVENTS}" >&2; exit 1; }
    echo "── checkpoint selection on $(basename "${VAL_EVENTS}") ──"
    best=""; best_b=""
    printf "step\tval_brier\n" > "${LOG_DIR}/val_select.tsv"
    for step in $(ls -d "${CKPT}"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n); do
        publish "-step${step}" 0 "${step}" || exit 1
        eval_model "${PUBLISHED}" "${VAL_EVENTS}" "" "" || { echo "FATAL: val eval of step ${step} failed" >&2; exit 1; }
        comp="$(ls -t "${LAB}"/runs/eval-market/"$(basename "${PUBLISHED}")"-*ev*/"${SLURM_JOB_ID:-local}"/*.completions.json 2>/dev/null | head -1)"
        b="$("${PY}" "${REPO}/scripts/val_brier.py" "${comp}" "${ARM}")" \
            || { echo "FATAL: could not score ${comp}" >&2; exit 1; }
        printf "%s\t%s\n" "${step}" "${b}" | tee -a "${LOG_DIR}/val_select.tsv"
        if [ -z "${best}" ] || "${PY}" -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "${b}" "${best_b}"; then
            [ -n "${best}" ] && rm -rf "${LAB:?}/${OUT_REL}-step${best}"
            best="${step}"; best_b="${b}"
        else
            rm -rf "${LAB:?}/${PUBLISHED}"
        fi
    done
    [ -n "${best}" ] || { echo "FATAL: no checkpoint to select from" >&2; exit 1; }
    rm -rf "${LAB:?}/${OUT_REL}"
    mv "${LAB}/${OUT_REL}-step${best}" "${LAB}/${OUT_REL}" || exit 1
    PUBLISHED="${OUT_REL}"
    echo "VALSELECT step ${best} val Brier ${best_b} -> ${PUBLISHED}"
    if [ "${PUSH_MODEL}" = 1 ]; then pt_push "${PUBLISHED}" || { echo "FATAL: push failed" >&2; exit 1; }; fi
else
    publish "" || exit 1
fi
rm -rf "${CKPT}"
RC=0
# HEADPROBE + marker arm: the eval also dumps the states its head read, at the
# head study's depths, so a head fitted after training can be scored on the
# model's own completions (head_probe_study.py own). Node-local, results only.
OWN_STATES=""; OWN_LAYERS=""
if [ "${HEADPROBE:-0}" = 1 ] && [ "${MARKER}" = 1 ]; then
    OWN_STATES="${LAB}/scratch/headprobe/own-$(basename "${PUBLISHED}").pt"
    OWN_LAYERS="$("${VERL09_VENV}/bin/python" -c "import json,sys; n=json.load(open(sys.argv[1]))['num_hidden_layers']; print(','.join(str(x) for x in sorted({max(1, round(d*n)) for d in (0.25,0.5,0.625,0.75,0.875,1.0)})))" "${LAB}/${PUBLISHED}/config.json")" \
        || { echo "FATAL: could not read num_hidden_layers" >&2; OWN_STATES=""; }
fi
if [ "${EVAL}" = 1 ]; then
    echo "── held-out eval on the local model (${DATA_REL}/eval_heldout.jsonl) ──"
    eval_model "${PUBLISHED}" "${LAB}/${DATA_REL}/eval_heldout.jsonl" "${OWN_STATES}" "${OWN_LAYERS}" \
        || { RC=$?; echo "FATAL: in-job eval exited ${RC}" >&2; }
fi
# A failed eval must not take the only copy of the model with it.
if [ "${RC}" != 0 ] && [ "${PUSH_MODEL}" != 1 ]; then
    echo "eval failed: pushing ${PUBLISHED} so it can be re-evaluated elsewhere" >&2
    pt_push "${PUBLISHED}" || echo "FATAL: fallback push failed too" >&2
fi
# HEADPROBE=1: before the node-local model is deleted, fit fresh cluster-CV
# heads on ITS states (scripts/head_probe_study.py, same fixed chains as the
# SFT study) -- did RL move the backbone, or only the head? Results only.
if [ "${HEADPROBE:-0}" = 1 ]; then
    echo "── head probe study on ${PUBLISHED} ──"
    BASE="${BASE}" FOLD="${FOLD}" RL_RUN="$(basename "${PUBLISHED}")" MODEL_LOCAL=1 OWN_STATES="${OWN_STATES}" \
        QUERY_FIT=0 QUERY_FILE= EXPORT_LAYER= EXPORT_POOL= \
        SLURM_GPUS_ON_NODE=1 CUDA_VISIBLE_DEVICES=0 \
        PYTHONPATH="${PYTHONPATH#"${PT_VLLM_PLUGIN_DIR:-}:"}" \
        bash "${PYTHIA_DIR}/slurm_head_probe_study.sh" \
        || echo "FATAL: in-job head probe study failed (the eval stands)" >&2
fi
[ "${KEEP_MODEL}" = 1 ] || rm -rf "${LAB:?}/${PUBLISHED}"
exit "${RC}"
