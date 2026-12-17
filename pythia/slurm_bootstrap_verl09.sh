#!/bin/bash
#SBATCH --account=pi-bll
#SBATCH --partition=short_hopper
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-03:00:00
#SBATCH --job-name=pt-boot09
#SBATCH --output=slurm-boot09-%j.out
#
# Build and PROVE the VeRL 0.9.1 training stack on a GPU node.
#
# The port exists because the old stack cannot load gemma-4 or Qwen3.8 at all
# (slurm_check_verl_arch.sh). "It resolved on bll01" is not "it runs here":
# the old stack learned that twice, with a flash-attn wheel that installed and
# then failed at import on glibc 2.28, and with an undeclared openai_harmony
# import that killed every rollout worker after 27 green pre-flight checks. So
# this job installs the lock ON A NODE and then exercises every model the
# port is for, on real prompts from the corpus they will be trained on:
#
#   1. the venv builds and imports verl, vllm, torch, transformers
#   2. CUDA is visible to this torch (cu130 against the node's driver)
#   3. for EACH model, in its own process: the architecture is in vLLM's
#      registry, the chat template renders gold prompts, the engine starts,
#      generates, and the answer PARSES -- the failure that matters is a
#      model that runs and never writes a <probability> span
#   4. the VeRL entry points the plan uses import: the SFT trainer, main_ppo,
#      and the engine workers
#
# One process per model, not one loop: vLLM does not reliably release the
# card within a process, so the second model would inherit the first's
# memory and fail for a reason that has nothing to do with the stack.
set -uo pipefail
PYTHIA_DIR="${PT_REPO:-${HOME}/prob-token}/pythia"
# shellcheck source=/dev/null
. "${PYTHIA_DIR}/lib/paths.sh"
# shellcheck source=/dev/null
source "${PYTHIA_DIR}/lib/gpu_util.sh"

MODELS="${MODELS:-models/Qwen3-8B models/gemma-4-26B-A4B-it models/Qwen3.8-27B}"
EVENTS_REL="${EVENTS_REL:-news_match/gold_h6_obvious_v5.jsonl}"
NPROMPT="${NPROMPT:-4}"
MAXTOK="${MAXTOK:-4096}"
MAXLEN="${MAXLEN:-12288}"
GPU_FRAC="${GPU_FRAC:-0.90}"
# THE BATCH CEILING, for hybrid models. Qwen3.8's linear-attention layers hold
# one recurrent-state block per live sequence, and on an 80 GB H100 its 51 GB
# of weights leave room for 310; vLLM's default of 1024 then refuses to
# capture CUDA graphs ("max_num_seqs (1024) exceeds available Mamba cache
# blocks (310)") -- job 324418. 256 fits, and a 290-row corpus never needs
# more live sequences than that.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"

pt_require_lab || exit 1
pt_require_gpus 1 || exit 1
echo "host         $(hostname -s)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

LOG_DIR="${LAB}/runs/boot-verl09/${SLURM_JOB_ID:-local}"
mkdir -p "${LOG_DIR}"
util_start "${LOG_DIR}"

pt_ensure_verl09_venv || exit 1
PY="${VERL09_VENV}/bin/python"
echo "interpreter  ${PY} ($("${PY}" -V 2>&1))"

[ -f "${LAB}/${EVENTS_REL}" ] || pt_stage_file "${EVENTS_REL}" || {
    echo "FATAL: could not stage ${EVENTS_REL}" >&2; exit 1; }

export HF_HOME="${LAB}/hf-cache"
export HF_HUB_OFFLINE=1
export PYTHONPATH="${REPO}/src:${REPO}/scripts:${PYTHONPATH:-}"
# The venv's bin is deliberately NOT on PATH: it holds ninja, and with ninja
# reachable vLLM starts a FlashInfer C++20 JIT build these nodes' compiler
# cannot finish, which then fails fatally mid-generate (job 324444). The
# linear-attention prefill runs on Triton instead -- see gdn_prefill_backend.
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# Same reasons as slurm_eval_market.sh: no JIT-able flashinfer here, and a
# shared NFS compile cache gives stale-handle failures under concurrency.
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_CACHE_ROOT="${LAB}/.cache/vllm-${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="${LAB}/.cache/inductor-${SLURM_JOB_ID:-local}"
export TRITON_CACHE_DIR="${LAB}/.cache/triton-${SLURM_JOB_ID:-local}"
mkdir -p "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

FAIL=0

echo "── 1+2+4. stack, CUDA, VeRL entry points ──"
"${PY}" - <<'PYEOF' || FAIL=1
import importlib, torch, transformers, vllm, verl
print(f"verl {verl.__version__} | vllm {vllm.__version__} | torch {torch.__version__}"
      f" | transformers {transformers.__version__}", flush=True)
assert torch.cuda.is_available(), "torch sees no CUDA device"
print(f"[ok  ] cuda: {torch.cuda.get_device_name(0)}", flush=True)
for mod in ("verl.trainer.sft_trainer", "verl.trainer.main_ppo",
            "verl.workers.engine_workers"):
    try:
        importlib.import_module(mod)
        print(f"[ok  ] import {mod}", flush=True)
    except Exception as e:
        print(f"[FAIL] import {mod}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        raise
try:
    import fla  # noqa: F401
    print(f"[ok  ] flash-linear-attention {getattr(fla, '__version__', '?')} "
          "(Qwen3.8's linear-attention layers, training forward)", flush=True)
except Exception as e:
    print(f"[FAIL] flash-linear-attention: {type(e).__name__}: {e}", flush=True)
    raise
try:
    import flash_attn  # noqa: F401
    print("[note] flash_attn is importable", flush=True)
except Exception as e:
    print(f"[note] no flash_attn ({type(e).__name__}); SDPA, remove_padding off",
          flush=True)
PYEOF

CHECK_PY="${LAB}/.boot09_${SLURM_JOB_ID:-local}.py"
cat > "${CHECK_PY}" <<'PYEOF'
import json, os, sys, time


def main():
    model, events, nprompt, maxtok, maxlen, frac, maxseqs = sys.argv[1:8]
    nprompt, maxtok, maxlen, frac = int(nprompt), int(maxtok), int(maxlen), float(frac)
    maxseqs = int(maxseqs)
    cfg = json.load(open(os.path.join(model, "config.json")))
    want = cfg["architectures"][0]
    from vllm.model_executor.models.registry import ModelRegistry
    ok = want in set(ModelRegistry.get_supported_archs())
    print(f"[{'ok  ' if ok else 'FAIL'}] {want} in vLLM registry", flush=True)
    if not ok:
        sys.exit(1)
    from prob_token.scoring import parse_text
    from data.market_prompt import build_prompt
    rows = [json.loads(l) for l in open(events)][:nprompt]
    prompts = [build_prompt(r, 8, 2000, "baseline", None) for r in rows]
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=frac,
              max_model_len=maxlen, max_num_seqs=maxseqs,
              # Triton, not FlashInfer: FlashInfer JIT-compiles C++20 and
              # these nodes' compiler cannot (job 324444). A no-op for models
              # with no linear-attention layers.
              gdn_prefill_backend="triton",
              trust_remote_code=True)
    print(f"[ok  ] engine up in {time.time() - t0:.0f}s", flush=True)
    tok = llm.get_tokenizer()
    chat = [tok.apply_chat_template([{"role": "user", "content": p}],
                                    tokenize=False, add_generation_prompt=True)
            for p in prompts]
    t0 = time.time()
    outs = llm.generate(chat, SamplingParams(temperature=0.0, max_tokens=maxtok))
    parsed = 0
    for r, o in zip(rows, outs):
        v = parse_text(o.outputs[0].text)
        parsed += v is not None
        print(f"  p0 {r['p_before']:.3f} -> truth {r['p_after']:.3f} | model {v} "
              f"| {len(o.outputs[0].token_ids)} tok", flush=True)
    print(f"[{'ok  ' if parsed else 'FAIL'}] parsed {parsed}/{len(outs)} in "
          f"{time.time() - t0:.0f}s", flush=True)
    sys.exit(0 if parsed else 1)


if __name__ == "__main__":
    main()
PYEOF

for M in ${MODELS}; do
    echo "── 3. ${M} ──"
    if [ ! -f "${LAB}/${M}/config.json" ]; then
        pt_stage "${M}" || { echo "[FAIL] could not stage ${M}"; FAIL=1; continue; }
    fi
    "${PY}" "${CHECK_PY}" "${LAB}/${M}" "${LAB}/${EVENTS_REL}" \
        "${NPROMPT}" "${MAXTOK}" "${MAXLEN}" "${GPU_FRAC}" "${MAX_NUM_SEQS}" || FAIL=1
done
rm -f "${CHECK_PY}"

util_report
echo "BOOT09 $([ "${FAIL}" = 0 ] && echo PASS || echo FAIL)"
exit "${FAIL}"
