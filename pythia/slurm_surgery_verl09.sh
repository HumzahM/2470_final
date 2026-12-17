#!/bin/bash
#SBATCH --account=pi-bll
#SBATCH --partition=short_hopper
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-03:00:00
#SBATCH --job-name=pt-surg09
#SBATCH --output=slurm-surg09-%j.out
#
# Add <|prob|> to one BASE model, on the VeRL 0.9.1 stack.
#
# NO GPU, so there is no --gres line: prepare_arm_checkpoints.py resizes two
# embedding matrices on the CPU and writes a checkpoint. Its smoke generation
# runs on the CPU too -- slow at 27B, and kept anyway, because a broken
# resize that leaves the model emitting noise is the one failure every
# other check would miss.
#
# WHY A SEPARATE LAUNCHER from slurm_surgery_qwen.sh: that one runs the old
# stack, whose transformers (4.57.6) cannot load gemma-4 or Qwen3.8 at all.
# The surgery code is shared; only the interpreter differs.
#
# BF16, NOT THE SCRIPT'S FP32 DEFAULT. The default exists because
# OpenForecaster shipped full-precision weights, so a bf16 save would have
# rounded the treatment arm while its control kept the exact ones. All three
# bases here are stored ENTIRELY in BF16 (Qwen3-8B 399/399 tensors,
# Qwen3.8-27B 1199/1199, gemma-4 1013/1013), so a bf16 surgery leaves every
# existing weight bit-identical to what the control arm loads and rounds
# only the two new rows -- and halves RAM and disk (27B: 52 GB, not 104).
#
# OUTPUT under models/verl09/, its own namespace, so this can never write
# over models/qwen3-8b-arms-* from the old stack.
set -uo pipefail
PYTHIA_DIR="${PT_REPO:-${HOME}/prob-token}/pythia"
# shellcheck source=/dev/null
. "${PYTHIA_DIR}/lib/paths.sh"

BASE_REL="${BASE_REL:?set BASE_REL=models/<base>}"
OUT_PARENT_REL="models/verl09"

pt_require_lab || exit 1
echo "host         $(hostname -s)"
echo "base         ${BASE_REL}"

if [ ! -f "${LAB}/${BASE_REL}/config.json" ]; then
    pt_stage "${BASE_REL}" || { echo "FATAL: could not stage ${BASE_REL}" >&2; exit 1; }
fi

pt_ensure_verl09_venv || exit 1
PY="${VERL09_VENV}/bin/python"
echo "interpreter  ${PY} ($("${PY}" -V 2>&1))"

export HF_HOME="${LAB}/hf-cache"
export HF_HUB_OFFLINE=1
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"

OUT_DIR="${LAB}/${OUT_PARENT_REL}"
mkdir -p "${OUT_DIR}"
cd "${REPO}"
"${PY}" scripts/prepare_arm_checkpoints.py \
    --base-model "${LAB}/${BASE_REL}" \
    --out-dir "${OUT_DIR}" \
    --arms prob_marker \
    --dtype bfloat16 \
    --device cpu
RC=$?

ARM_REL="${OUT_PARENT_REL}/$(basename "${BASE_REL}")-prob_marker"
echo "produced     ${ARM_REL}"
ls -la "${LAB}/${ARM_REL}" 2>/dev/null | tail -n +2

# PUSH TO DURABLE: /hpc_temp is node-local, and the SFT jobs that consume this
# will not land on this node.
if [ "${RC}" -eq 0 ]; then
    pt_push "${ARM_REL}" || { echo "FATAL: push failed; the arm exists only on $(hostname -s)" >&2; RC=1; }
fi
echo "SURG09 $([ "${RC}" = 0 ] && echo PASS || echo FAIL) ${ARM_REL}"
exit "${RC}"
