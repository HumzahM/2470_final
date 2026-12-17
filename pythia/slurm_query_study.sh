#!/bin/bash
#SBATCH --account=pi-bll
#SBATCH --partition=short_hopper
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-04:00:00
#SBATCH --job-name=pt-query
#SBATCH --output=slurm-query-%j.out
# Does a learned query recover the readout? (2026-12-14) On a node-local copy
# of the untrained model with <|prob|> added: fit the marker's input embedding
# as a query at HEAD_LAYER (scripts/fit_query.py, backbone frozen), install
# it, then run the probe study on that model -- "on" (AT the marker) against
# "at" (before it) -- and export the read-at-marker head. Nothing is pushed
# but the logs (runs/headprobe/<BASE>-fold<F>-nosft-q/<job>/, query.pt there).
#   BASE=Qwen3-8B FOLD=0 HEAD_LAYER=32 sbatch pythia/slurm_query_study.sh
set -uo pipefail
PYTHIA_DIR="${PT_REPO:-${HOME}/prob-token}/pythia"
# shellcheck source=/dev/null
. "${PYTHIA_DIR}/lib/paths.sh"
BASE="${BASE:?}"; FOLD="${FOLD:?}"; HEAD_LAYER="${HEAD_LAYER:?}"
REL="models/verl09/sft/${BASE}-prob_marker-fold${FOLD}-nosft-q"
pt_require_lab || exit 1
cleanup() { local rc=$?; rm -rf "${LAB:?}/${REL}"; return "${rc}"; }
pt_on_exit cleanup
pt_stage "models/verl09/${BASE}-prob_marker" || { echo "FATAL: could not stage the surgery model" >&2; exit 1; }
rm -rf "${LAB:?}/${REL}" && mkdir -p "$(dirname "${LAB}/${REL}")" \
    && cp -a "${LAB}/models/verl09/${BASE}-prob_marker" "${LAB}/${REL}" \
    || { echo "FATAL: could not copy the surgery model to ${REL}" >&2; exit 1; }
BASE="${BASE}" FOLD="${FOLD}" SFT_VARIANT=-nosft-q EXPORT_LAYER="${HEAD_LAYER}" EXPORT_POOL=on \
    QUERY_FIT=1 MODEL_LOCAL=1 EXPORT_PUSH=0 \
    bash "${PYTHIA_DIR}/slurm_head_probe_study.sh"
