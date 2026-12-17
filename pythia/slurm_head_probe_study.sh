#!/bin/bash
#SBATCH --account=pi-bll
#SBATCH --partition=short_hopper
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-04:00:00
#SBATCH --job-name=pt-headprobe
#SBATCH --output=slurm-headprobe-%j.out
#
# Readout study (2026-11-26): layer x pooling x fit objective for the marker
# head, teacher-forced on one SFT backbone and fold (scripts/head_probe_study.py).
#   BASE, FOLD     model and fold
#   SFT_VARIANT    backbone suffix ('' = original best-of-8 SFT)
#   HEAD_DATA      fold data with head_rows_truth.jsonl, readout_heldout.jsonl
# Pushes runs/headprobe/<tag>/<job>/ (json + log). The features stay on the node.
set -uo pipefail
PYTHIA_DIR="${PT_REPO:-${HOME}/prob-token}/pythia"
# shellcheck source=/dev/null
. "${PYTHIA_DIR}/lib/paths.sh"
# shellcheck source=/dev/null
source "${PYTHIA_DIR}/lib/gpu_util.sh"
BASE="${BASE:?}"; FOLD="${FOLD:?}"
SFT_VARIANT="${SFT_VARIANT:-}"
EXPORT_LAYER="${EXPORT_LAYER:-}"
HEAD_DATA="${HEAD_DATA:-data/gold_folds_rand8}"
case "${SFT_VARIANT}" in ''|-[A-Za-z0-9._]*) ;; *) echo "FATAL: SFT_VARIANT must be empty or start with '-'" >&2; exit 1 ;; esac
# RL_RUN: read an RL checkpoint's states instead (models/verl09/rl/<RL_RUN>),
# e.g. RL_RUN=Qwen3-8B-prob_marker-fold0-fm-rfc-s1 -- did RL move the backbone?
RL_RUN="${RL_RUN:-}"
case "${RL_RUN}" in ''|[A-Za-z0-9._-]*) ;; *) echo "FATAL: bad RL_RUN" >&2; exit 1 ;; esac
# UNTRAINED=1: the untrained model with <|prob|> added (models/verl09/<BASE>-prob_marker).
UNTRAINED="${UNTRAINED:-0}"
if [ -n "${RL_RUN}" ]; then
    MODEL_REL="models/verl09/rl/${RL_RUN}"
elif [ "${UNTRAINED}" = 1 ]; then
    MODEL_REL="models/verl09/${BASE}-prob_marker"
else
    MODEL_REL="models/verl09/sft/${BASE}-prob_marker-fold${FOLD}${SFT_VARIANT}"
fi
DATA_REL="${HEAD_DATA}/${BASE}/fold${FOLD}"
pt_require_lab || exit 1
pt_require_gpus 1 || exit 1
# STAGE UNLESS THIS JOB BUILT IT. "config.json exists" is not "the model is
# here": a job cancelled mid-rsync leaves a partial copy with its config and
# no tokenizer (gemma probes 347529-532), and pt_stage -- which marks done only
# after a complete copy, and resumes a partial one -- is the only judge of a
# staged copy. A model this job made (the base chain's SFT, the RL launcher's
# HEADPROBE model) is never on bll01: MODEL_LOCAL=1 says so, and a local
# config with no durable copy means the same for callers that predate it.
if [ "${MODEL_LOCAL:-0}" = 1 ] || { [ -f "${LAB}/${MODEL_REL}/config.json" ] && \
        ! ssh -o BatchMode=yes "${BLL01_HOST}" "test -f '${DURABLE}/${MODEL_REL}/config.json'"; }; then
    echo "  model built in this job: ${MODEL_REL}"
else
    pt_stage "${MODEL_REL}" || { echo "FATAL: could not stage ${MODEL_REL}" >&2; exit 1; }
fi
[ -f "${LAB}/${MODEL_REL}/config.json" ] || { echo "FATAL: no ${MODEL_REL} on this node" >&2; exit 1; }
for f in head_rows_truth.jsonl readout_heldout.jsonl; do
    pt_stage_file "${DATA_REL}/${f}" || { echo "FATAL: could not stage ${DATA_REL}/${f}" >&2; exit 1; }
done
pt_ensure_verl09_venv || exit 1
PY="${VERL09_VENV}/bin/python"
export HF_HOME="${LAB}/hf-cache" HF_HUB_OFFLINE=1
export PYTHONPATH="${REPO}/src:${REPO}/scripts:${PYTHONPATH:-}"
export FLA_DISABLE_BACKEND_DISPATCH="${FLA_DISABLE_BACKEND_DISPATCH:-1}"
TAG="${BASE}-fold${FOLD}${SFT_VARIANT}"
[ "${UNTRAINED}" = 1 ] && TAG="${BASE}-fold${FOLD}-untrained"
[ -n "${RL_RUN}" ] && TAG="rl-${RL_RUN}"
LOG_DIR="${LAB}/runs/headprobe/${TAG}/${SLURM_JOB_ID:-local}"
mkdir -p "${LOG_DIR}"
util_start "${LOG_DIR}"
# Kept (not a model; ~0.3 GB) so a refit with other fits/grids needs no GPU:
# FIT_ONLY=1 reruns only the fit from it.
FEAT="${LAB}/scratch/headprobe/${TAG}.pt"
mkdir -p "$(dirname "${FEAT}")"
cd "${REPO}"
RC=0
# QUERY_FIT=1 (needs EXPORT_LAYER, MODEL_LOCAL=1): before extracting, learn the
# <|prob|> embedding as a query at that layer (scripts/fit_query.py: backbone
# frozen, only the marker's input row and a selection head trained) and
# install the row into THIS node-local model. Never on a staged durable copy.
if [ "${QUERY_FIT:-0}" = 1 ]; then
    if [ -z "${EXPORT_LAYER}" ] || [ "${MODEL_LOCAL:-0}" != 1 ]; then
        echo "FATAL: QUERY_FIT=1 needs EXPORT_LAYER and a node-local model (MODEL_LOCAL=1)" >&2; RC=1
    else
        if [ -n "${QUERY_FILE:-}" ]; then
            # a query already fitted for this model and fold (runs/headprobe/.../query.pt)
            pt_stage_file "${QUERY_FILE}" || { echo "FATAL: could not stage ${QUERY_FILE}" >&2; RC=1; }
            [ "${RC}" = 0 ] && cp "${LAB}/${QUERY_FILE}" "${LOG_DIR}/query.pt"
            echo "query from ${QUERY_FILE}"
        else
            "${PY}" scripts/fit_query.py fit --model-dir "${LAB}/${MODEL_REL}" --data "${LAB}/${DATA_REL}" \
                --layer "${EXPORT_LAYER}" --out "${LOG_DIR}/query.pt" > "${LOG_DIR}/query.log" 2>&1 || RC=1
            grep -E "rows train|round [0-9]+ val|RESULT|FATAL|Error" "${LOG_DIR}/query.log"
        fi
        [ "${RC}" = 0 ] && { "${PY}" scripts/fit_query.py apply --model-dir "${LAB}/${MODEL_REL}" \
            --query "${LOG_DIR}/query.pt" || RC=1; }
        [ "${RC}" = 0 ] || echo "FATAL: query fit failed (${LOG_DIR}/query.log)" >&2
    fi
    # features of the model before the row went in must not be reused
    rm -f "${FEAT}"
fi
[ "${FIT_ONLY:-0}" = 1 ] && [ -f "${FEAT}" ] || "${PY}" scripts/head_probe_study.py extract --model-dir "${LAB}/${MODEL_REL}" \
    --data "${LAB}/${DATA_REL}" --out "${FEAT}" > "${LOG_DIR}/extract.log" 2>&1 || RC=1
tail -3 "${LOG_DIR}/extract.log"
# SKIP_FIT=1: only extract (and EXPORT_LAYER / OWN_STATES below).
if [ "${SKIP_FIT:-0}" != 1 ]; then
    [ "${RC}" = 0 ] && { "${PY}" scripts/head_probe_study.py fit --features "${FEAT}" \
        --out "${LOG_DIR}/study.json" --threads 8 > "${LOG_DIR}/fit.log" 2>&1 || RC=1; }
    tail -60 "${LOG_DIR}/fit.log"
fi
# EXPORT_LAYER=L (SFT only): write the train-fold head at layer L as
# ${MODEL_REL}/prob_head_L<L>.pt -- the starting head of a layer-L RL arm
# (PROB_HEAD_FILE=prob_head_L<L>.pt) -- and push that one file (a head, not
# the backbone). EXPORT_FIT: brier (default) or kl.
EXPORT_LAYER="${EXPORT_LAYER:-}"
# EXPORT_POOL: at (default; the state predicting the marker) or on (the state
# AT the marker: the learned-query readout), written as prob_head_L<L>on.pt
EXPORT_POOL="${EXPORT_POOL:-at}"
case "${EXPORT_POOL}" in at) _PSUF="" ;; on) _PSUF="on" ;; *) echo "FATAL: EXPORT_POOL must be at or on" >&2; exit 1 ;; esac
case "${EXPORT_LAYER}" in ''|[1-9]|[1-9][0-9]|[1-9][0-9][0-9]) ;; *) echo "FATAL: EXPORT_LAYER must be a layer number" >&2; exit 1 ;; esac
if [ "${RC}" = 0 ] && [ -n "${EXPORT_LAYER}" ]; then
    if [ -n "${RL_RUN}" ]; then
        echo "FATAL: EXPORT_LAYER is for the SFT starting head, not an RL run" >&2; RC=1
    else
        _HF="prob_head_L${EXPORT_LAYER}${_PSUF}.pt"
        # EXPORT_NOVAL=1: leave the SFT-val clusters out of the fit and write
        # prob_head_L<L>_noval.pt, never pushed -- the head a coefficient
        # sweep scores on those same clusters (slurm_coef_select.sh).
        _EXCL=()
        if [ "${EXPORT_NOVAL:-0}" = 1 ]; then
            # the exact events the sweep scores (gold_rows carry cluster_id)
            _VAL_REL="${DATA_ROOT:-data/gold_folds}/${BASE}/fold${FOLD}/eval_val.jsonl"
            pt_stage_file "${_VAL_REL}" || RC=1
            _EXCL=(--exclude-clusters "${LAB}/${_VAL_REL}")
            _HF="prob_head_L${EXPORT_LAYER}${_PSUF}_noval.pt"
            EXPORT_PUSH=0
        fi
        [ "${RC}" = 0 ] && "${PY}" scripts/head_probe_study.py export --features "${FEAT}" --layer "${EXPORT_LAYER}" \
            --fit "${EXPORT_FIT:-brier}" --pool "${EXPORT_POOL}" --out "${LAB}/${MODEL_REL}/${_HF}" --threads 8 "${_EXCL[@]}" \
            > "${LOG_DIR}/export.log" 2>&1 || RC=1
        cat "${LOG_DIR}/export.log"
        [ "${RC}" = 0 ] && cp "${LAB}/${MODEL_REL}/${_HF}" "${LOG_DIR}/${_HF}"
        # EXPORT_PUSH=0: a chain using its own SFT's head in-job must not
        # overwrite the pushed head other chains train against.
        [ "${RC}" = 0 ] && [ "${EXPORT_PUSH:-1}" = 1 ] && { pt_push "${MODEL_REL}/${_HF}" || RC=1; }
    fi
fi
# OWN_STATES: the eval's dumped marker states (eval_market_update.py
# --dump-states) -- fit on these fixed chains, read on the model's own
# held-out completions: the post-training eval head.
if [ "${RC}" = 0 ] && [ -n "${OWN_STATES:-}" ]; then
    if [ -f "${OWN_STATES}" ]; then
        "${PY}" scripts/head_probe_study.py own --features "${FEAT}" --own "${OWN_STATES}" \
            --out "${LOG_DIR}/own.json" --threads 8 > "${LOG_DIR}/own.log" 2>&1 || RC=1
        cat "${LOG_DIR}/own.log"
    else
        echo "FATAL: OWN_STATES=${OWN_STATES} does not exist" >&2; RC=1
    fi
fi
util_report
pt_push "runs/headprobe/${TAG}" || true
[ "${RC}" = 0 ] && echo "HEADPROBE PASS ${TAG}" || echo "FATAL: head probe study exited ${RC}" >&2
exit "${RC}"
