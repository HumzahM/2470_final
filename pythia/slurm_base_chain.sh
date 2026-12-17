#!/bin/bash
#SBATCH --account=pi-bll
#SBATCH --partition=standard_hopper,bll
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=1024G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-16:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --job-name=pt-chain
#SBATCH --output=slurm-chain-%j.out
# One fold of one arm of the belief-updating study, in ONE allocation: SFT,
# held-out eval, and whatever needs that SFT's backbone. Models are never
# pushed to bll01, so the SFT'd backbone lives only on this node and is deleted
# at exit.
#
#   ARM=baseline            1. text SFT   2. held-out eval ("text SFT")
#                           3. RL=1: text RL, seed SEED ("text RL")
#   ARM=prob_marker         1. plain marker SFT   2. held-out eval ("pt SFT")
#                           3. head probe study; exports the layer-HEAD_LAYER
#                              head the head-loss SFT trains against (pushed
#                              only when RL=0)
#                           4. RL=1: marker RL from this SFT ("pt RL plain")
#   ARM=prob_marker COEF=10 1. SFT with the head loss against that frozen head
#                           2. held-out eval with it, forced marker ("pt SFT hl10")
#                           3. RL=1: marker RL from this SFT ("pt RL")
#
# TASK=metaculus runs the same arms on the forecasting task: data/metaculus_folds
# (scripts/make_binary_data.py; one split, FOLD=0), names suffixed -mc, Brier
# reward, RL checkpoint chosen on val, scored by scripts/binary_table.py.
# TASK=binary is the same on the Kalshi + Polymarket set (data/binary_folds,
# -bin, last RL step).
#
# The SFT directory carries no seed, so two seeds of one fold must not share a
# node: chain them (sbatch --dependency=afterany:<previous seed>).
#
#   BASE=Llama-3.1-8B-Instruct ARM=prob_marker FOLD=0 HEAD_LAYER=28 sbatch pythia/slurm_base_chain.sh
#   BASE=Llama-3.1-8B-Instruct ARM=prob_marker FOLD=0 HEAD_LAYER=28 COEF=10 RL=1 SEED=1 sbatch pythia/slurm_base_chain.sh
#   BASE=Llama-3.1-8B-Instruct ARM=baseline FOLD=0 RL=1 SEED=1 sbatch pythia/slurm_base_chain.sh
set -uo pipefail
FOLD="${FOLD:?set FOLD=0..4}"
BASE="${BASE:?set BASE}"
ARM="${ARM:?set ARM=baseline|prob_marker}"
RL="${RL:-0}"
SEED="${SEED:-1}"
EVAL_SFT="${EVAL_SFT:-1}"
HEAD_LAYER="${HEAD_LAYER:-}"
COEF="${COEF:-}"
TASK="${TASK:-gold}"
# DESIGN=full (default): both arms SFT on the whole chain, then RL.
# DESIGN=minimal (2026-12-14): NEITHER arm is SFT'd. The text arm's RL starts
# from the untrained model; the marker arm's from the untrained model with
# <|prob|> added (models/verl09/<BASE>-prob_marker), its layer-HEAD_LAYER head
# a ridge probe fitted on that model's states. RL and eval force the marker,
# so the model never has to learn to emit it. (The first minimal design put an
# SFT loss on <|prob|></probability> only: with no negatives it learned to
# emit <|prob|> everywhere -- job 360592, notes/negative_results.md.)
# Runs are suffixed -nosft so they never share a dir with the full design's.
DESIGN="${DESIGN:-full}"
# PW_COEF: the pathwise term's lambda in the marker arm's RL (default 10). 0 is
# the GRPO-only ablation: the refit head still reads the reward, but no gradient
# runs through it into the backbone. A non-default value gets its own SFT dir
# (-pw<coef>), since seeds of one fold sharing a node share that dir.
PW_COEF="${PW_COEF:-10}"
# READ_AT=marker (2026-12-14): the head reads the state AT <|prob|> -- the
# marker as a learned query -- not the one predicting it (heads.head_read_at).
# Its head is prob_head_L<L>on.pt. QUERY_FIT=1 first learns the marker's
# input embedding as that query, backbone frozen (scripts/fit_query.py), and
# installs it in this node's copy. Both are marker-arm, minimal-design only.
READ_AT="${READ_AT:-before}"
QUERY_FIT="${QUERY_FIT:-0}"
case "${READ_AT}" in before|marker) ;; *) echo "FATAL: READ_AT must be before or marker" >&2; exit 1 ;; esac
case "${QUERY_FIT}" in 0|1) ;; *) echo "FATAL: QUERY_FIT must be 0 or 1" >&2; exit 1 ;; esac
if [ "${READ_AT}" = marker ] && { [ "${ARM}" != prob_marker ] || [ "${DESIGN}" != minimal ]; }; then
    echo "FATAL: READ_AT=marker is for ARM=prob_marker DESIGN=minimal" >&2; exit 1
fi
[ "${QUERY_FIT}" = 1 ] && [ "${READ_AT}" != marker ] && { echo "FATAL: QUERY_FIT=1 needs READ_AT=marker" >&2; exit 1; }
# QUERY_JOB: install the query a slurm_query_study.sh job fitted for this
# model and fold, instead of fitting it again in every seed's chain.
QUERY_JOB="${QUERY_JOB:-}"
QUERY_FILE=""
if [ -n "${QUERY_JOB}" ]; then
    [[ "${QUERY_JOB}" =~ ^[0-9]+$ ]] && [ "${QUERY_FIT}" = 1 ] \
        || { echo "FATAL: QUERY_JOB must be a job id, with QUERY_FIT=1" >&2; exit 1; }
    QUERY_FILE="runs/headprobe/${BASE}-fold${FOLD}-nosft-q/${QUERY_JOB}/query.pt"
fi
[[ "${PW_COEF}" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "FATAL: PW_COEF must be a non-negative number" >&2; exit 1; }
case "${DESIGN}" in full|minimal) ;; *) echo "FATAL: DESIGN must be full or minimal" >&2; exit 1 ;; esac
[ "${DESIGN}" = minimal ] && [ -n "${COEF}" ] && { echo "FATAL: DESIGN=minimal takes no head loss (COEF)" >&2; exit 1; }
[ "${DESIGN}" = minimal ] && [ "${RL}" != 1 ] \
    && { echo "FATAL: DESIGN=minimal has no SFT, so it needs RL=1" >&2; exit 1; }
case "${ARM}" in baseline|prob_marker) ;; *) echo "FATAL: ARM must be baseline or prob_marker" >&2; exit 1 ;; esac
if [ "${ARM}" = prob_marker ]; then
    case "${HEAD_LAYER}" in [1-9]|[1-9][0-9]) ;; *) echo "FATAL: ARM=prob_marker needs HEAD_LAYER" >&2; exit 1 ;; esac
elif [ -n "${COEF}" ]; then
    echo "FATAL: COEF (the head loss) applies to ARM=prob_marker only" >&2; exit 1
fi
case "${TASK}" in
    gold)   DATA_ROOT=data/gold_folds; HEAD_DATA=data/gold_folds_rand8; TSUF="" ;;
    binary) DATA_ROOT=data/binary_folds; HEAD_DATA=data/binary_folds; TSUF="-bin"
            [ "${FOLD}" = 0 ] || { echo "FATAL: TASK=binary has one split; FOLD=0" >&2; exit 1; } ;;
    # Metaculus forecasting (the main forecasting experiment). RL keeps the
    # checkpoint with the best VAL Brier (slurm_rl_verl09.sh VAL_SELECT), one
    # pass over the ~2,000 training questions, a checkpoint every 20 steps.
    metaculus) DATA_ROOT=data/metaculus_folds; HEAD_DATA=data/metaculus_folds; TSUF="-mc"
            [ "${FOLD}" = 0 ] || { echo "FATAL: TASK=metaculus has one split; FOLD=0" >&2; exit 1; }
            export VAL_SELECT=1 EPOCHS="${EPOCHS:-1}" SAVE_FREQ="${SAVE_FREQ:-20}" ;;
    *) echo "FATAL: TASK must be gold, binary or metaculus" >&2; exit 1 ;;
esac
export DATA_ROOT HEAD_DATA
HF="prob_head_L${HEAD_LAYER}$([ "${READ_AT}" = marker ] && echo on).pt"
VARIANT="${TSUF}${COEF:+-spw${COEF}}"
[ "${DESIGN}" = minimal ] && VARIANT="${TSUF}-nosft"
[ "${QUERY_FIT}" = 1 ] && VARIANT="${VARIANT}-q"
if [ "${PW_COEF}" != 10 ]; then
    { [ "${ARM}" = prob_marker ] && [ "${RL}" = 1 ]; } || { echo "FATAL: PW_COEF applies to ARM=prob_marker RL=1 only" >&2; exit 1; }
    VARIANT="${VARIANT}-pw${PW_COEF}"
fi
# the frozen head the head-loss SFT trains against: this task's plain SFT's export
SFT_HEAD_REL="models/verl09/sft/${BASE}-prob_marker-fold${FOLD}${TSUF}/${HF}"
# Run every stage from a node-local snapshot of the code. Slurm spools this
# script, but the stages it calls are read from NFS lazily, hours later: a
# deploy that replaces one under a running job -- even by rename -- makes bash
# end that stage silently with rc 0 (360171 trained Llama RL for 2 h, then
# skipped checkpoint selection and the held-out eval and said CHAIN PASS).
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${PT_SNAPSHOT:-}" ]; then
    _src="${PT_REPO:-${HOME}/prob-token}"
    _snap="${TMPDIR:-/tmp}/pt-code-${SLURM_JOB_ID}"
    rm -rf "${_snap}" && mkdir -p "${_snap}" || { echo "FATAL: cannot create ${_snap}" >&2; exit 1; }
    for _d in src scripts pythia configs; do
        cp -a "${_src}/${_d}" "${_snap}/" || { echo "FATAL: could not snapshot ${_src}/${_d}" >&2; exit 1; }
    done
    export PT_REPO="${_snap}" PT_SNAPSHOT="${_src}"
    echo "code snapshot ${_src} -> ${_snap}"
fi
PYTHIA_DIR="${PT_REPO:-${HOME}/prob-token}/pythia"
cd "${PT_REPO:-${HOME}/prob-token}"
# shellcheck source=/dev/null
. "${PYTHIA_DIR}/lib/paths.sh"
OUT_REL="models/verl09/sft/${BASE}-${ARM}-fold${FOLD}${VARIANT}"
cleanup() { local rc=$?; rm -rf "${LAB:?}/${OUT_REL}"; return "${rc}"; }
pt_on_exit cleanup
trap 'echo "USR1: wall clock approaching" >&2; exit 143' USR1
DATA_REL="${DATA_ROOT}/${BASE}/fold${FOLD}"

# The minimal design has no SFT: the text arm RLs from the base model; the
# marker arm's "SFT dir" is a node-local copy of the untrained model with
# <|prob|> added, so the probe study and RL read it exactly as they read an SFT.
NO_SFT=0
[ "${DESIGN}" = minimal ] && NO_SFT=1
if [ "${NO_SFT}" = 1 ] && [ "${ARM}" = prob_marker ]; then
    echo "══ no SFT: ${OUT_REL} <- models/verl09/${BASE}-prob_marker (untrained, <|prob|> added) ══"
    pt_stage "models/verl09/${BASE}-prob_marker" || { echo "FATAL: could not stage the surgery model" >&2; exit 1; }
    rm -rf "${LAB:?}/${OUT_REL}" && mkdir -p "$(dirname "${LAB}/${OUT_REL}")" \
        && cp -a "${LAB}/models/verl09/${BASE}-prob_marker" "${LAB}/${OUT_REL}" \
        || { echo "FATAL: could not copy the surgery model to ${OUT_REL}" >&2; exit 1; }
    [ -f "${LAB}/${OUT_REL}/config.json" ] || { echo "FATAL: no config.json in ${OUT_REL}" >&2; exit 1; }
fi

if [ "${NO_SFT}" = 0 ]; then
echo "══ SFT: ${BASE} ${ARM}${VARIANT} fold ${FOLD} (design ${DESIGN}) ══"
SFT_EXTRA=()
[ -n "${VARIANT}" ] && SFT_EXTRA=(VARIANT="${VARIANT}")
[ -n "${COEF}" ] && SFT_EXTRA+=(SFT_PATHWISE_COEF="${COEF}" HEAD_LAYER="${HEAD_LAYER}" SFT_HEAD_REL="${SFT_HEAD_REL}")
env "${SFT_EXTRA[@]}" BASE="${BASE}" ARM="${ARM}" FOLD="${FOLD}" KEEP_MODEL=1 PUSH_MODEL=0 HEADVAR=0 \
    bash "${PYTHIA_DIR}/slurm_sft_verl09.sh" || { echo "FATAL: SFT failed" >&2; exit 1; }
if [ -n "${COEF}" ]; then
    [ -f "${LAB}/${OUT_REL}/${HF}" ] || { echo "FATAL: no ${HF} in ${OUT_REL}" >&2; exit 1; }
fi
fi

if [ "${EVAL_SFT}" = 1 ] && [ "${NO_SFT}" = 0 ]; then
    echo "══ held-out eval of the SFT ══"
    # The head-loss SFT is read through the head it was trained against, with
    # the marker forced, as the RL evals are; the plain SFT through its own
    # final-layer head.
    EVAL_EXTRA=()
    [ -n "${COEF}" ] && EVAL_EXTRA=(HEAD_FILE="${HF}" FORCE_MARKER=1)
    env "${EVAL_EXTRA[@]}" ARM="${ARM}" GPU_FRAC=0.92 \
        MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-16384}" MAX_MODEL_LEN="${EVAL_MAX_MODEL_LEN:-24576}" \
        MODEL_REL="${OUT_REL}" EVENTS="${LAB}/${DATA_REL}/eval_heldout.jsonl" \
        HELD_OUT_AGAINST= CUDA_VISIBLE_DEVICES=0 \
        bash "${PYTHIA_DIR}/slurm_eval_market.sh" || { echo "FATAL: SFT eval failed" >&2; exit 1; }
fi

if [ "${ARM}" = prob_marker ] && [ -z "${COEF}" ]; then
    echo "══ head probe study, exporting the layer-${HEAD_LAYER} head ══"
    # One card of this allocation: the study refuses a GPU count it did not ask
    # for. With RL=1 the exported head is this SFT's own and is not pushed, so
    # the head-loss chains keep reading the pushed one.
    BASE="${BASE}" FOLD="${FOLD}" SFT_VARIANT="${VARIANT}" EXPORT_LAYER="${HEAD_LAYER}" MODEL_LOCAL=1 \
        EXPORT_POOL="$([ "${READ_AT}" = marker ] && echo on || echo at)" QUERY_FIT="${QUERY_FIT}" QUERY_FILE="${QUERY_FILE}" CUDA_VISIBLE_DEVICES=0 SLURM_GPUS_ON_NODE=1 \
        EXPORT_PUSH="$([ "${RL}" = 1 ] && echo 0 || echo 1)" \
        bash "${PYTHIA_DIR}/slurm_head_probe_study.sh" || { echo "FATAL: head probe study failed" >&2; exit 1; }
fi

# Centring needs a pathwise term; GRPO-only (PW_COEF 0) runs uncentred.
PW_CENTER="$(awk -v c="${PW_COEF}" 'BEGIN{print (c+0 > 0) ? 1 : 0}')"
if [ "${RL}" = 1 ]; then
    echo "══ RL seed ${SEED} from the ${ARM}${VARIANT} SFT ══"
    if [ "${ARM}" = prob_marker ]; then
        BASE="${BASE}" ARM=prob_marker FOLD="${FOLD}" SEED="${SEED}" SFT_VARIANT="${VARIANT}" \
            PROB_HEAD_FILE="${HF}" PT_FORCE_MARKER=1 PT_REFIT=1 \
            PT_PATHWISE_COEF="${PW_COEF}" PT_PATHWISE_NORM=token PT_PATHWISE_CENTER="${PW_CENTER}" \
            HEADPROBE=1 KEEP_MODEL=0 PUSH_MODEL=0 \
            bash "${PYTHIA_DIR}/slurm_rl_verl09.sh" || { echo "FATAL: RL failed" >&2; exit 1; }
    else
        BASE="${BASE}" ARM=baseline FOLD="${FOLD}" SEED="${SEED}" SFT_VARIANT="${VARIANT}" KEEP_MODEL=0 PUSH_MODEL=0 \
            RL_FROM_BASE="${NO_SFT}" \
            bash "${PYTHIA_DIR}/slurm_rl_verl09.sh" || { echo "FATAL: RL failed" >&2; exit 1; }
    fi
fi
echo "CHAIN PASS ${BASE} ${ARM}${VARIANT} fold ${FOLD} rl ${RL} seed ${SEED}"
