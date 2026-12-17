#!/bin/bash
#SBATCH --account=pi-bll
#SBATCH --partition=short_hopper
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=1024G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-04:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --job-name=pt-sft09
#SBATCH --output=slurm-sft09-%j.out
#
# Matched SFT on one gold fold, one arm, one model -- VeRL 0.9.1 stack.
#
# WHAT IS MATCHED. Both arms train on the IDENTICAL base-model reasoning chain
# per event with the identical clipped target (scripts/make_gold_fold_data.py);
# they differ only in the answer span -- a decimal for the baseline,
# <|prob|> for the marker arm -- and the marker arm starts from the surgered
# checkpoint (base + one embedding row). Same data, same steps, same
# hyperparameters, same seed: the channel is the only difference.
#
# THE MARKER ARM'S HEAD is refitted HERE, on this job's own SFT'd backbone,
# because token cross-entropy gives the head no gradient and leaves it
# byte-identical while the backbone underneath it changes (the stage-3
# finding: native rho 0.62 -> -0.02). fit_prob_head.py --chat-format reads h
# at exactly the position the rollout will, with targets clipped to
# [0.01, 0.99].
#
# THE PER-ITEM SEQUENCE IS THE INFERENCE SEQUENCE. data.custom_cls points at
# prob_token.sft_dataset.InferenceAlignedSFTDataset; VeRL's stock dataset
# refuses both Qwens and drops the first four response tokens on gemma-4.
#
# NO FLASH-ATTN: SDPA (eager for gpt-oss: pt_attn_impl) through model.override_config, and use_remove_padding
# off (it needs flash-attn's varlen kernels); the engine pads the unpadded
# batch itself.
#
# SIZE: 4 GPUs fits Qwen3-8B (fp32 master + Adam is ~128 GB, sharded 4 ways).
# The 26B/27B models need 8 cards (see OPTIM_OFFLOAD below); an H200 node
# allocates ~2,015 GiB, so --mem=2048G is refused -- use 1800G.
set -uo pipefail
PYTHIA_DIR="${PT_REPO:-${HOME}/prob-token}/pythia"
# shellcheck source=/dev/null
. "${PYTHIA_DIR}/lib/paths.sh"
# shellcheck source=/dev/null
source "${PYTHIA_DIR}/lib/gpu_util.sh"

BASE="${BASE:?set BASE=Qwen3-8B|Llama-3.1-8B-Instruct|gpt-oss-20b|phi-4}"
ARM="${ARM:?set ARM=baseline|prob_marker}"
FOLD="${FOLD:?set FOLD=0..4}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-1e-5}"
# 16, not the market SFT's 64: a fold has ~200 examples, and 64 would be three
# optimizer steps an epoch. 16 is ~13.
TRAIN_BSZ="${TRAIN_BSZ:-16}"
MICRO_BSZ="${MICRO_BSZ:-1}"
# MEASURED with the exact encoder: Qwen3-8B max 7,269 tokens, gemma-4 max
# 5,213. The dataset REFUSES to truncate -- a cut chain loses its answer --
# so this must cover the longest example; the 27B passes its own value.
MAX_LENGTH="${MAX_LENGTH:-8192}"
SEED="${SEED:-1}"
# OPTIMIZER OFFLOAD DOES NOT MAKE A 26B FIT ON FOUR 80 GB CARDS -- measured,
# not assumed (gemma SFT 324680, 324791). VeRL parks Adam in host memory
# BETWEEN steps and loads it back for optimizer_step, so at the step each
# card holds fp32 weights + grads + both moments: 26B x 16 B / 4 = ~104 GB.
# The OOM is in adam.py _init_group. The 26B/27B models need EIGHT cards
# (~54 GB each at the step): submit with
#   --gres=gpu:8 --cpus-per-task=64 --mem=1800G
# Kept as a knob because it does lower memory during forward/backward.
OPTIM_OFFLOAD="${OPTIM_OFFLOAD:-False}"
# PARAMETERS IN HOST MEMORY TOO, for the 27B: its chains run to 18,195
# tokens, so a single sequence's fp32 logits over a 248k vocabulary are
# ~18 GB on top of ~54 GB of sharded weights and grads -- past an 80 GB H100.
# With parameters offloaded FSDP streams one unit at a time; slower, and
# the SFT is ~24 steps.
PARAM_OFFLOAD="${PARAM_OFFLOAD:-False}"
# Log-probs without materialising the logits (VeRL's FusedLinearForPPO, torch
# backend, chunked). The 27B at 18k tokens x 248k vocab spends ~18 GB per fp32
# logits tensor and log_softmax doubles it -- OOM on 80 GB cards even with
# params and Adam offloaded (325343/325344). Supported for qwen3_5 in 0.9.1.
FUSED_KERNELS="${FUSED_KERNELS:-False}"
case "${FUSED_KERNELS}" in True|False) ;; *) echo "FATAL: FUSED_KERNELS must be True or False" >&2; exit 1 ;; esac

case "${ARM}" in
    baseline)    MODEL_REL="models/${BASE}" ;;
    prob_marker) MODEL_REL="models/verl09/${BASE}-prob_marker" ;;
    *) echo "FATAL: ARM must be baseline or prob_marker, got '${ARM}'" >&2; exit 1 ;;
esac
case "${FOLD}" in
    0|1|2|3|4) ;;
    *) echo "FATAL: FOLD must be 0..4, got '${FOLD}'" >&2; exit 1 ;;
esac
# SFT VARIANTS (2026-11-19 study). DATA_ROOT picks the fold data (e.g.
# data/gold_folds_rand8: one RANDOM candidate per event instead of the one
# closest to p_after); VARIANT suffixes the output so a variant never
# overwrites the run it is compared with; ANSWER_ONLY=1 puts the loss on the
# answer span and end of turn only (prob_token.sft_dataset answer_only),
# leaving the reasoning the model's own.
DATA_ROOT="${DATA_ROOT:-data/gold_folds}"
# THE MODEL STAYS ON THE NODE (2026-11-19). Training is minutes; pushing the
# weights to bll01 was the job's longest phase, with every GPU idle (gemma
# 103 GB/run, 27B 47+ min). Anything that needs the backbone now runs HERE,
# in the same allocation: the marker arm's three heads and the held-out
# readout check (HEADVAR=1, the SFT study's head half), sharded over every
# GPU. Results, logs and the head files are pushed; the weights are deleted
# at the end unless KEEP_MODEL=1, and pushed only with PUSH_MODEL=1 (for a
# backbone a later job -- an eval, RL -- will stage). Retraining is cheaper
# than the push.
PUSH_MODEL="${PUSH_MODEL:-0}"
KEEP_MODEL="${KEEP_MODEL:-${PUSH_MODEL}}"
HEADVAR="${HEADVAR:-1}"
HEAD_DATA="${HEAD_DATA:-data/gold_folds_rand8}"
# The head block's own limit: held-out candidates are the untrained model's
# chains, longer than its SFT rows (27B max 18,296). 18432 is what the 1-GPU
# head checks used on every model, so the numbers stay comparable; a lower
# value would SKIP long chains, not truncate them.
HEAD_MAX_LEN="${HEAD_MAX_LEN:-18432}"
VARIANT="${VARIANT:-}"
ANSWER_ONLY="${ANSWER_ONLY:-0}"
case "${VARIANT}" in ''|-[A-Za-z0-9._]*) ;; *) echo "FATAL: VARIANT must be empty or start with '-'" >&2; exit 1 ;; esac
case "${ANSWER_ONLY}" in 0) AO_ARGS=() ;; 1) AO_ARGS=(+data.answer_only=True) ;;
    *) echo "FATAL: ANSWER_ONLY must be 0 or 1" >&2; exit 1 ;; esac
# MARKER_ONLY=1 (the minimal design, 2026-12-13): loss on <|prob|></probability>
# only, the chain kept as context (prob_token.sft_dataset marker_only).
MARKER_ONLY="${MARKER_ONLY:-0}"
case "${MARKER_ONLY}" in 0) ;; 1) AO_ARGS+=(+data.marker_only=True) ;;
    *) echo "FATAL: MARKER_ONLY must be 0 or 1" >&2; exit 1 ;; esac
if [ "${MARKER_ONLY}" = 1 ]; then
    [ "${ARM}" = prob_marker ] || { echo "FATAL: MARKER_ONLY=1 is for ARM=prob_marker (the text arm has no marker)" >&2; exit 1; }
    [ "${ANSWER_ONLY}" = 0 ] || { echo "FATAL: MARKER_ONLY and ANSWER_ONLY are exclusive" >&2; exit 1; }
fi
if [ "${DATA_ROOT}" != "data/gold_folds" ] || [ "${ANSWER_ONLY}" = 1 ] || [ "${MARKER_ONLY}" = 1 ]; then
    [ -n "${VARIANT}" ] || { echo "FATAL: a non-default DATA_ROOT, ANSWER_ONLY or MARKER_ONLY needs a VARIANT suffix" >&2; exit 1; }
fi
# SFT HEAD LOSS (2026-11-30). SFT_PATHWISE_COEF > 0 adds, to the token
# cross-entropy, COEF * KL(p_after || head(h)) at the state that predicts
# <|prob|> -- the RL's pathwise term (PT_PATHWISE_NORM=token: the marker
# weighs one trained token), with true labels on every training chain. The
# head is FROZEN: SFT_HEAD_REL (default: this fold's existing layer-32 head,
# fit on the plain SFT's train chains; never the held-out fold), read at its
# own layer; only the backbone learns. Without it the SFT gives the head no
# gradient at all, so the marker arm never trained its number.
# The frozen head is written to the output as prob_head_L<HEAD_LAYER>.pt (the
# name the RL's PROB_HEAD_FILE and the eval's HEAD_FILE take). HEAD_LAYER
# (default 32, Qwen3-8B's) names the file only; the head reads the layer in
# its own spec. Llama-3.1-8B (32 layers) uses 28, the same ~0.89 depth.
HEAD_LAYER="${HEAD_LAYER:-32}"
case "${HEAD_LAYER}" in [1-9]|[1-9][0-9]) ;; *) echo "FATAL: HEAD_LAYER must be a layer number" >&2; exit 1 ;; esac
SFT_PATHWISE_COEF="${SFT_PATHWISE_COEF:-0}"
SFT_HEAD_TARGET="${SFT_HEAD_TARGET:-p_after}"
SFT_HEAD_REL="${SFT_HEAD_REL:-models/verl09/sft/${BASE}-prob_marker-fold${FOLD}/prob_head_L${HEAD_LAYER}.pt}"
PW_ARGS=()
if awk "BEGIN{exit !(${SFT_PATHWISE_COEF} > 0)}"; then
    [ "${ARM}" = prob_marker ] || { echo "FATAL: SFT_PATHWISE_COEF needs ARM=prob_marker" >&2; exit 1; }
    [ -n "${VARIANT}" ] || { echo "FATAL: SFT_PATHWISE_COEF needs a VARIANT suffix" >&2; exit 1; }
    case "${SFT_HEAD_TARGET}" in p_after|target) ;; *)
        echo "FATAL: SFT_HEAD_TARGET must be p_after or target" >&2; exit 1 ;; esac
    PW_ARGS=(model.external_lib=prob_token.verl09_marker "+data.pt_head_target=${SFT_HEAD_TARGET}")
fi
DATA_REL="${DATA_ROOT}/${BASE}/fold${FOLD}"
TAG="${BASE}-${ARM}-fold${FOLD}${VARIANT}"
OUT_REL="models/verl09/sft/${TAG}"

pt_require_lab || exit 1
N_GPUS="$(pt_gpu_count)"
pt_require_gpus "${N_GPUS}" || exit 1
if [ $((TRAIN_BSZ % (N_GPUS * MICRO_BSZ))) -ne 0 ]; then
    echo "FATAL: TRAIN_BSZ ${TRAIN_BSZ} not divisible by ${N_GPUS} GPUs x" \
         "micro ${MICRO_BSZ}" >&2
    exit 1
fi
echo "host         $(hostname -s)  gpus ${N_GPUS}"
echo "arm          ${ARM}  base ${BASE}  fold ${FOLD}"
echo "model        ${MODEL_REL}"
echo "train        epochs ${EPOCHS} lr ${LR} bsz ${TRAIN_BSZ} micro ${MICRO_BSZ} max_len ${MAX_LENGTH} seed ${SEED} optim_offload ${OPTIM_OFFLOAD} param_offload ${PARAM_OFFLOAD} fused ${FUSED_KERNELS} answer_only ${ANSWER_ONLY} marker_only ${MARKER_ONLY}"

if [ ! -f "${LAB}/${MODEL_REL}/config.json" ]; then
    pt_stage "${MODEL_REL}" || { echo "FATAL: could not stage ${MODEL_REL}" >&2; exit 1; }
fi
for f in "sft_${ARM}.parquet" "sft_${ARM}_val.parquet" "sft_${ARM}.jsonl" \
         "sft_${ARM}_val.jsonl" "manifest.json"; do
    pt_stage_file "${DATA_REL}/${f}" || { echo "FATAL: could not stage ${DATA_REL}/${f}" >&2; exit 1; }
done
HV_REL="${HEAD_DATA}/${BASE}/fold${FOLD}"
if [ "${#PW_ARGS[@]}" -gt 0 ]; then
    pt_stage_file "${SFT_HEAD_REL}" || { echo "FATAL: could not stage ${SFT_HEAD_REL}" >&2; exit 1; }
    export PT_MARKER_READOUT=1 PT_SFT_PATHWISE=1 PT_PATHWISE_COEF="${SFT_PATHWISE_COEF}" \
           PT_PATHWISE_NORM=token PT_PATHWISE_CENTER=0 PT_REFIT=0 PT_HEAD_PG=0 \
           PROB_HEAD_FILE="${LAB}/${SFT_HEAD_REL}"
    echo "head loss    coef ${SFT_PATHWISE_COEF} target ${SFT_HEAD_TARGET} head ${SFT_HEAD_REL} (frozen)"
fi
if [ "${ARM}" = prob_marker ] && [ "${HEADVAR}" = 1 ]; then
    for f in head_rows_own.jsonl head_rows_truth.jsonl readout_heldout.jsonl; do
        pt_stage_file "${HV_REL}/${f}" || { echo "FATAL: could not stage ${HV_REL}/${f}" >&2; exit 1; }
    done
fi

pt_ensure_verl09_venv || exit 1
PY="${VERL09_VENV}/bin/python"
echo "interpreter  ${PY} ($("${PY}" -V 2>&1))"

export HF_HOME="${LAB}/hf-cache"
export HF_HUB_OFFLINE=1
export PYTHONPATH="${REPO}/src:${REPO}/scripts:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="${LAB}/.cache/inductor-${SLURM_JOB_ID:-local}"
export TRITON_CACHE_DIR="${LAB}/.cache/triton-${SLURM_JOB_ID:-local}"
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

LOG_DIR="${LAB}/runs/sft09/${TAG}/${SLURM_JOB_ID:-local}"
CKPT="${LOG_DIR}/ckpt"
mkdir -p "${LOG_DIR}"
util_start "${LOG_DIR}"

_PT_PUSHED=0
pt_push_logs() {
    local rc=$?
    [ "${_PT_PUSHED}" = 1 ] && return "${rc}"
    _PT_PUSHED=1
    # LOGS ONLY. The checkpoint is never pushed from here: on success the
    # model has already been copied to OUT_REL and is pushed from there, and
    # pushing ckpt/ as well would move a second full copy of the weights.
    rm -rf "${CKPT}" 2>/dev/null
    pt_push "runs/sft09/${TAG}" || true
    return "${rc}"
}
pt_on_exit pt_push_logs
trap 'echo "USR1: wall clock approaching" >&2; exit 143' USR1

cd "${REPO}"
"${PY}" -m torch.distributed.run --standalone --nproc_per_node="${N_GPUS}" \
    -m verl.trainer.sft_trainer \
    model.path="${LAB}/${MODEL_REL}" \
    model.use_remove_padding=False \
    +model.override_config.attn_implementation="$(pt_attn_impl "${LAB}/${MODEL_REL}")" \
    model.enable_gradient_checkpointing=True \
    model.use_fused_kernels="${FUSED_KERNELS}" \
    model.trust_remote_code=True \
    data.train_files="${LAB}/${DATA_REL}/sft_${ARM}.parquet" \
    data.val_files="${LAB}/${DATA_REL}/sft_${ARM}_val.parquet" \
    data.custom_cls.path="${REPO}/src/prob_token/sft_dataset.py" \
    data.custom_cls.name=InferenceAlignedSFTDataset \
    "${AO_ARGS[@]}" "${PW_ARGS[@]}" \
    data.pad_mode=no_padding \
    data.max_length="${MAX_LENGTH}" \
    data.truncation=error \
    data.train_batch_size="${TRAIN_BSZ}" \
    data.micro_batch_size_per_gpu="${MICRO_BSZ}" \
    data.use_dynamic_bsz=False \
    optim.lr="${LR}" \
    engine.optimizer_offload="${OPTIM_OFFLOAD}" \
    engine.param_offload="${PARAM_OFFLOAD}" \
    trainer.total_epochs="${EPOCHS}" \
    trainer.seed="${SEED}" \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    trainer.logger='[console]' \
    trainer.project_name=gold-sft \
    trainer.experiment_name="${TAG}" \
    trainer.default_local_dir="${CKPT}" \
    checkpoint.save_contents='[hf_model]' \
    2>&1 | tee "${LOG_DIR}/sft.log" &
PID=$!
util_wait "${PID}" && RC=0 || RC=$?
[ "${RC}" -ne 0 ] && { echo "FATAL: SFT exited ${RC}" >&2; util_report; exit "${RC}"; }

HF="$(ls -d "${CKPT}"/global_step_*/huggingface 2>/dev/null | sort -V | tail -1)"
if [ -z "${HF}" ] || ! ls "${HF}"/*.safetensors >/dev/null 2>&1; then
    echo "FATAL: no HF model under ${CKPT}" >&2; util_report; exit 1
fi
echo "hf model     ${HF}"
mkdir -p "$(dirname "${LAB}/${OUT_REL}")"
rm -rf "${LAB}/${OUT_REL}"
# mv, not cp: the same filesystem, and a 100 GB copy is minutes of idle GPUs.
mv "${HF}" "${LAB}/${OUT_REL}" && rm -rf "${CKPT}"
# bf16, which is what every consumer loads (vLLM, fit_prob_head, readout).
# Before the feature pass: its cache key is the weights' mtime, and eight
# workers then read half the bytes.
"${PY}" scripts/cast_bf16.py "${LAB}/${OUT_REL}" \
    || { echo "FATAL: bf16 cast failed" >&2; util_report; exit 1; }
# The event's date in the saved template (prob_token.chat_dates): the RL
# rollout and every eval render from this directory. Idempotent.
"${PY}" -m prob_token.chat_dates "${LAB}/${OUT_REL}" \
    || { echo "FATAL: chat template date patch failed" >&2; util_report; exit 1; }
# Processor configs: vLLM needs them for gemma-4 / Qwen3.8 even on text, and
# VeRL's HF save writes them only when it built a processor from the source
# directory -- the marker arm's came out without (27B folds 1-2, gemma all
# folds), so its evals and rollouts died on "Can't load feature extractor".
# The base model's directory is the authority; the surgery dir is a copy.
for _pf in processor_config.json preprocessor_config.json video_preprocessor_config.json; do
    for _src in "${LAB}/${MODEL_REL}" "${LAB}/models/${BASE}"; do
        if [ ! -f "${LAB}/${OUT_REL}/${_pf}" ] && [ -f "${_src}/${_pf}" ]; then
            cp "${_src}/${_pf}" "${LAB}/${OUT_REL}/${_pf}"
        fi
    done
done

if [ "${ARM}" = prob_marker ]; then
    # The surgery's metadata names the marker and carries the head spec; the
    # head itself is REFITTED below, on this backbone.
    cp "${LAB}/${MODEL_REL}/prob_token_metadata.json" "${LAB}/${OUT_REL}/"
    cp "${LAB}/${MODEL_REL}"/prob_head*.pt "${LAB}/${OUT_REL}/"
    if [ "${#PW_ARGS[@]}" -gt 0 ]; then
        # the head the backbone was trained against, under the RL/eval name
        cp "${LAB}/${SFT_HEAD_REL}" "${LAB}/${OUT_REL}/prob_head_L${HEAD_LAYER}.pt"
        cp "${LAB}/${SFT_HEAD_REL}" "${LOG_DIR}/prob_head_L${HEAD_LAYER}.pt"
    fi
    # HEAD_FIT_NOVAL=1 fits the head on the training chains only, so the
    # SFT-val events stay unseen by it (slurm_coef_select.sh scores on them).
    if [ "${HEAD_FIT_NOVAL:-0}" = 1 ]; then
        cat "${LAB}/${DATA_REL}/sft_prob_marker.jsonl" > "${LOG_DIR}/head_rows.jsonl"
    else
        cat "${LAB}/${DATA_REL}/sft_prob_marker.jsonl" \
            "${LAB}/${DATA_REL}/sft_prob_marker_val.jsonl" > "${LOG_DIR}/head_rows.jsonl"
    fi
    # ONE pass over every chain any head needs, one worker per GPU, each
    # loading the backbone once. The fits and the readout then read caches.
    FEAT="${LAB}/scratch/feats-${SLURM_JOB_ID:-local}-${TAG}"
    mkdir -p "${FEAT}"
    ROWS=("${LOG_DIR}/head_rows.jsonl")
    CACHES=("${FEAT}/sft.pt")
    if [ "${HEADVAR}" = 1 ]; then
        ROWS+=("${LAB}/${HV_REL}/head_rows_own.jsonl" "${LAB}/${HV_REL}/readout_heldout.jsonl")
        CACHES+=("${FEAT}/own.pt" "${FEAT}/heldout.pt")
    fi
    echo "── marker features: ${#ROWS[@]} row files over ${N_GPUS} GPUs ──"
    phase features
    _PIDS=()
    for _s in $(seq 0 $((N_GPUS - 1))); do
        # Forward only, so fla's Triton path is allowed (the Hopper refusal is
        # the gated-delta BACKWARD) -- what the 1-GPU head checks ran. One
        # compile cache per worker: eight JITs into one dir is a race.
        mkdir -p "${TRITON_CACHE_DIR}/w${_s}"
        CUDA_VISIBLE_DEVICES="${_s}" FLA_DISABLE_BACKEND_DISPATCH=1 \
        TRITON_CACHE_DIR="${TRITON_CACHE_DIR}/w${_s}" \
            "${PY}" scripts/marker_features.py extract \
            --model-dir "${LAB}/${OUT_REL}" --shard "${_s}" --nshards "${N_GPUS}" \
            --max-len "${HEAD_MAX_LEN}" --rows "${ROWS[@]}" --out-prefix "${FEAT}/part" \
            > "${LOG_DIR}/features_${_s}.log" 2>&1 &
        _PIDS+=($!)
    done
    _FRC=0
    for _p in "${_PIDS[@]}"; do wait "${_p}" || _FRC=1; done
    cat "${LOG_DIR}"/features_*.log | grep -E "^shard|Error|error" | tail -40
    [ "${_FRC}" -ne 0 ] && { echo "FATAL: feature extraction failed" >&2; util_report; exit 1; }
    "${PY}" scripts/marker_features.py merge --model-dir "${LAB}/${OUT_REL}" \
        --nshards "${N_GPUS}" --max-len "${HEAD_MAX_LEN}" --rows "${ROWS[@]}" \
        --out-prefix "${FEAT}/part" --caches "${CACHES[@]}" \
        || { echo "FATAL: feature merge failed" >&2; util_report; exit 1; }
    phase heads
    fit() {   # $1 = examples, $2 = cache, $3 = out, rest = extra args
        local ex="$1" c="$2" o="$3"; shift 3
        "${PY}" scripts/fit_prob_head.py --model-dir "${LAB}/${OUT_REL}" \
            --examples "${ex}" --features-cache "${c}" --out "${LAB}/${OUT_REL}/${o}" \
            --chat-format --solver ridge --max-len "${HEAD_MAX_LEN}" --gate warn "$@" \
            2>&1 | tee "${LOG_DIR}/fit_${o%.pt}.log"
        return "${PIPESTATUS[0]}"
    }
    # The three fits are CPU ridge solves over cached features (~40 s each,
    # GPUs at 0% -- canary 332067), so they run side by side, not in turn.
    echo "── head fits on the SFT'd backbone (SFT chain; all candidates -> own / -> p_after) ──"
    fit "${LOG_DIR}/head_rows.jsonl" "${FEAT}/sft.pt" prob_head.pt > /dev/null &
    _FP=($!)
    if [ "${HEADVAR}" = 1 ]; then
        fit "${LAB}/${HV_REL}/head_rows_own.jsonl" "${FEAT}/own.pt" prob_head_all8own.pt > /dev/null &
        _FP+=($!)
        fit "${LAB}/${HV_REL}/head_rows_own.jsonl" "${FEAT}/own.pt" prob_head_all8truth.pt \
            --targets-from "${LAB}/${HV_REL}/head_rows_truth.jsonl" > /dev/null &
        _FP+=($!)
    fi
    _HRC=0
    for _p in "${_FP[@]}"; do wait "${_p}" || _HRC=1; done
    grep -hE "held-out \(cluster|constant-mean|wrote " "${LOG_DIR}"/fit_prob_head*.log
    [ "${_HRC}" -ne 0 ] && { echo "FATAL: a head fit failed (see ${LOG_DIR}/fit_*.log)" >&2; util_report; exit 1; }
    if [ "${HEADVAR}" = 1 ]; then
        # runs/headvar/<model>-fold<F><variant>/<job>: where
        # scripts/sft_study_table.py reads, beside the old 1-GPU jobs' output.
        HV_OUT="runs/headvar/${BASE}-fold${FOLD}${VARIANT}/${SLURM_JOB_ID:-local}"
        mkdir -p "${LAB}/${HV_OUT}"
        echo "── readout check on held-out candidates ──"
        "${PY}" scripts/readout_check.py --model-dir "${LAB}/${OUT_REL}" \
            --rows "${LAB}/${HV_REL}/readout_heldout.jsonl" --features-cache "${FEAT}/heldout.pt" \
            --heads prob_head.pt prob_head_all8own.pt prob_head_all8truth.pt \
            --out "${LAB}/${HV_OUT}/readout.json" 2>&1 | tee "${LAB}/${HV_OUT}/readout.log"
        [ "${PIPESTATUS[0]}" -ne 0 ] && { echo "FATAL: readout check failed" >&2; util_report; exit 1; }
        cp "${LAB}/${OUT_REL}"/prob_head*.pt "${LAB}/${OUT_REL}"/prob_head*.fit.json \
           "${LAB}/${OUT_REL}/prob_token_metadata.json" "${LAB}/${HV_OUT}/" 2>/dev/null
        pt_push "runs/headvar/${BASE}-fold${FOLD}${VARIANT}" || true
    else
        cp "${LAB}/${OUT_REL}"/prob_head*.pt "${LOG_DIR}/"
    fi
    rm -rf "${FEAT}"
fi

util_report
# The sweep's success test: written only here, after every step above.
date +%s > "${LOG_DIR}/SFT_DONE"
if [ "${PUSH_MODEL}" = 1 ]; then
    pt_push "${OUT_REL}" || { echo "FATAL: push failed; ${OUT_REL} exists only on $(hostname -s)" >&2; exit 1; }
elif [ "${KEEP_MODEL}" != 1 ]; then
    rm -rf "${LAB:?}/${OUT_REL}"
    echo "  model not kept (PUSH_MODEL=0 KEEP_MODEL=0): retrain to use it"
fi
echo "SFT09 PASS ${OUT_REL}"
exit 0
