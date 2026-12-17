# Native LLM Probability Representations for Forecasting

Code for the CSCI 2470 final project. The question: does an LLM update its beliefs better when its
probability is **read from a hidden state** than when it **writes the number as text**?

The task is belief updating on prediction markets. The model sees a Polymarket question, the price
just before a burst of Reuters news, and the news itself. It predicts the price 6 hours later. The
score is KL(p_after ‖ p̂) / KL(p_after ‖ p_before), called **KL/hold**, averaged over 5 folds split by
market cluster. Lower is better, and 1.0 means "no better than ignoring the news".

> **Note on the reported numbers.** The probability-token results in the paper's table were
> produced *before* the most recent fix to the forced-marker step, which this repository contains.
> In the earlier runs:
> - The probability-token prompt told the model to emit `<|prob|>` itself.
> - The model could sample that token on its own.
> - Generation was cut at the first `<probability>` tag anywhere, including inside the reasoning.
>
> So the head sometimes read a state from mid-thought, and many long reasoning rollouts were
> clipped. The fix makes three changes:
> - Both arms use the same prompt.
> - `<|prob|>` is banned from sampling (`PT_BAN_MARKER=1`).
> - The tag counts only after `</think>` (`PT_STOP_AFTER_THINK=1`).
>
> The text-arm cells are not affected by the fix. We submitted a full rerun of the
> probability-token cells with the fixed code, but could not get enough cluster compute before
> the deadline, so the table has not been updated.

## Method

Two arms per model share the same prompt (`src/data/market_prompt.py`). Each prompt asks for a final
answer in `<probability> </probability>` tags.

- **Text arm.** The model reasons and then writes `<probability>0.63</probability>`. The number is
  parsed from the text.
- **Probability-token arm.** A token `<|prob|>` is added to the vocabulary. The model can never
  sample it: its logit is set to −100 with a vLLM `logit_bias` (`PT_BAN_MARKER=1`). After the
  reasoning (`</think>`), generation is cut at the first `<probability>` and we append `<|prob|>`
  ourselves (`PT_STOP_AFTER_THINK=1`). A readout head reads the hidden state h at `<|prob|>` from
  layer L, about 0.9 of the model's depth, and computes p̂ = σ(wᵀ standardize(h) + b).

The pipeline for the probability-token arm:

1. **Insert the token** (`pythia/slurm_surgery_verl09.sh`, `src/prob_token/tokenizer.py`). Its input
   embedding starts as the mean of the digit, decimal and percent token embeddings, plus a small
   jitter.
2. **Fit the query** (`scripts/fit_query.py`, `pythia/slurm_query_study.sh`). The model is frozen.
   Only the `<|prob|>` input embedding is trained, with an L2 penalty on its distance from the
   initialization. Fitting alternates Adam steps with a ridge refit of the head. The data is the
   untrained model's own sampled reasoning on the training events, with the target p_after. The
   best round is picked on a cluster-held-out 20% of the training events.
3. **Run RL** (`pythia/slurm_rl_verl09.sh`, `src/prob_token/verl09_marker.py`). This is GRPO in VeRL
   0.9.1 with vLLM rollouts, and the reward is −KL(p_after ‖ p̂). The pathwise term
   (`PW_COEF=10`) also backpropagates λ·KL through the head into the model. `PW_COEF=0` gives
   GRPO only. The head is not trained by gradient. Instead, w and b are refit every step
   (`src/prob_token/pt_refit.py`), using L2-penalized logistic regression on the policy's own recent
   hidden states, shrunk toward the initial ridge head.

The text arm is the same RL loop from the untrained model, rewarded on the parsed number. Neither
arm is SFT'd (`DESIGN=minimal`).

## Layout

```
src/prob_token/   head, readout, rewards, on-policy head refit, VeRL hooks (verl09_marker.py),
                  forced-marker logic (pt_rl_signals.py)
src/data/         the prompt (market_prompt.py) and the SFT/RL row builders
scripts/          data building, query fit, eval, table, figures; submit_paper.sh submits every cell
pythia/           SLURM launchers (named after our cluster)
  slurm_base_chain.sh      one fold of one arm: query install -> head export -> RL -> held-out eval
  slurm_query_study.sh     the query fit (1 GPU)
  slurm_rl_verl09.sh       GRPO + pathwise (VeRL 0.9.1, vLLM 0.24)
  slurm_eval_market.sh     held-out eval (vLLM 0.33)
  slurm_surgery_verl09.sh  adds <|prob|> to a base model
  slurm_sample_belief_reasoning.sh  samples the reasoning chains the query is fit on
  lib/paths.sh             staging, venvs; configure PT_LAB, PT_DURABLE, BLL01_HOST here
prompts/          the data-pipeline prompts (gemma relevance filter, Qwen judges)
data_curation/    hand-review drops for the gold set
tests/            unit tests (pytest)
```

## Data

The data is **not included**, because the Reuters news (Refinitiv) is licensed. Polymarket
questions and prices are public. The gold set has 290 news→price events in 233 market clusters, and
was built in these steps (paper §2.2):

1. Match Reuters headlines to Polymarket questions by rare-word overlap (`scripts/match_news.py`).
2. **gemma-4-26B-A4B-it** decides whether each (article, market) pair bears on the question. See
   `prompts/relevance_gemma.md`.
3. Articles matched to the same market within 24 hours form one event, keyed on the first article.
   We fetch 10-minute prices: p_before is the last price at or before that article, and p_after is
   the price 6 hours later.
4. **Qwen3-4B-Instruct-2507** and **Qwen3-30B-A3B-Instruct-2507** each label the trigger article
   SETTLES / SHIFTS / IRRELEVANT, with a direction. See `prompts/judge_qwen.md`.
5. Filter to the gold set (`scripts/build_gold_v5.sh`, `scripts/build_gold_corpus.py`):
   - both judges agree;
   - the price moved at least 0.10 in the direction the judges agreed on;
   - the market was unresolved after the window (0.005 < p_after < 0.995);
   - the price moved less than 0.2 in the prior 24 hours;
   - at most two events per cluster;
   - the hand drops in `data_curation/` are removed.

Each gold row has `event_id`, `cluster_id`, the question and resolution criteria, `p_before`,
`p_after`, the timestamps and the articles. With a file in that format, the steps below reproduce
the table.

## Reproducing the table

Python 3.12. Use `uv sync` for the local tools and tests. The cluster venvs are built from
`requirements-verl09.in` (RL) and `requirements-label.lock` (eval) by `pythia/lib/paths.sh`. We ran
on 4× H100/H200 nodes.

```bash
# once per model: add <|prob|>, then sample 8 untrained reasoning chains per event
BASE_REL=models/Qwen3-8B sbatch pythia/slurm_surgery_verl09.sh
ARM=baseline MODEL_REL=models/Qwen3-8B EVENTS=<gold.jsonl> sbatch pythia/slurm_sample_belief_reasoning.sh

# per model: fold data. gold_folds feeds RL and eval; gold_folds_rand8 (one random chain
# of the 8 per event) feeds the query fit.
python scripts/make_gold_fold_data.py --gold <gold.jsonl> --chains <chains.jsonl> \
    --out-dir data/gold_folds/Qwen3-8B
python scripts/make_gold_fold_data.py --gold <gold.jsonl> --chains <chains.jsonl> \
    --raw <chains.raw.jsonl> --select random --out-dir data/gold_folds_rand8/Qwen3-8B

# no-think ablation: a copy of Qwen3-8B whose chat template disables thinking
python scripts/make_nothink_model.py models/Qwen3-8B models/Qwen3-8B-nothink

# every cell: query fits, pt RL (PW 10 and 0), text RL; 5 folds x 5 models, seed 1
SLURM_OPTS="--account=<acct> --partition=<gpu partition> --time=06:00:00" scripts/submit_paper.sh

# the table (5-fold means per cell)
python scripts/gold_table.py
```

Model-specific settings are in `scripts/submit_paper.sh`:

| Model | Layer L | Notes |
|---|---|---|
| Qwen3-8B | 32 | |
| Qwen3-8B (no-think) | 32 | |
| Llama-3.1-8B-Instruct | 28 | No think block. Its dated chat template is filled by `prob_token.chat_dates`. |
| phi-4 | 35 | 12k eval tokens, rollout TP 2, actor offload. |
| phi-4-reasoning | 35 | As phi-4, with sampling temperature 0.8. |

Figures: `python scripts/plot_gold_examples.py` (needs the gold set and price history) and
`python scripts/plot_architecture.py`.

## Frameworks and models

- [VeRL](https://github.com/volcengine/verl) 0.9.1 (RL training) and
  [vLLM](https://github.com/vllm-project/vllm) (generation)
- [PyTorch](https://pytorch.org) and [Hugging Face Transformers](https://github.com/huggingface/transformers)
- GRPO: Shao et al., *DeepSeekMath*, 2024
- Models: Qwen3-8B, Qwen3-4B/30B-A3B-Instruct-2507, Llama-3.1-8B-Instruct, phi-4,
  phi-4-reasoning, gemma-4-26B-A4B-it
- Inspired by BitTokens (Kreitner et al., ICML 2026) and BLF (Murphy, 2026)
