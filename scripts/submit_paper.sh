#!/bin/bash
# Submit every cell of the paper's table: for each model x fold (0-4),
#   1. a query fit (1 GPU; the <|prob|> embedding, model frozen),
#   2. probability-token RL with GRPO + pathwise (PW_COEF=10) and GRPO only (PW_COEF=0),
#      each after its fold's query fit,
#   3. text RL from the untrained model.
# The untrained text column is the held-out eval each text-RL chain runs first.
# Seed 1 only. Edit SLURM_OPTS for your cluster; the #SBATCH headers in pythia/*.sh
# are overridden by these flags.
set -euo pipefail
cd "$(dirname "$0")/.."
export PT_REPO="${PT_REPO:-$PWD}"
SLURM_OPTS="${SLURM_OPTS:---time=06:00:00}"
R4="$SLURM_OPTS --gres=gpu:4 --cpus-per-task=32 --mem=500G"
RPHI="$SLURM_OPTS --gres=gpu:4 --cpus-per-task=32 --mem=900G"   # 4x H200 (141 GB)
PHIX=",EVAL_MAX_NEW_TOKENS=12288,EVAL_MAX_MODEL_LEN=16384,ROLLOUT_TP=2,ACTOR_OFFLOAD=1"
PT=",ARM=prob_marker,READ_AT=marker,QUERY_FIT=1"
COMMON="ALL,PT_REPO=$PT_REPO,TASK=gold,DESIGN=minimal,RL=1,SEED=1"

run() {  # BASE HEAD_LAYER RESOURCES EXTRA_ENV
  local B=$1 L=$2 R=$3 X=$4
  for F in 0 1 2 3 4; do
    qj=$(sbatch --parsable $SLURM_OPTS --export=ALL,PT_REPO=$PT_REPO,BASE=$B,FOLD=$F,HEAD_LAYER=$L \
         pythia/slurm_query_study.sh)
    for PW in 10 0; do
      sbatch --parsable $R --dependency=afterok:$qj --job-name=pt-query \
        --export=$COMMON,BASE=$B,FOLD=$F,HEAD_LAYER=$L,PW_COEF=$PW,QUERY_JOB=$qj$PT$X \
        pythia/slurm_base_chain.sh
    done
    sbatch --parsable $R --job-name=pt-text \
      --export=$COMMON,BASE=$B,FOLD=$F,ARM=baseline$X pythia/slurm_base_chain.sh
  done
}

# Layer L = the layer closest to 0.9 of the model's depth.
run Qwen3-8B              32 "$R4"   ""
run Qwen3-8B-nothink      32 "$R4"   ""      # scripts/make_nothink_model.py
run Llama-3.1-8B-Instruct 28 "$R4"   ""
run phi-4                 35 "$RPHI" "$PHIX"
run phi-4-reasoning       35 "$RPHI" "$PHIX,TEMPERATURE=0.8"
