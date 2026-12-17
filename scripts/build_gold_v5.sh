#!/bin/bash
# Rebuild gold_h6_obvious_v5.jsonl: 290 events, 233 clusters, hand-read.
#
# THIS COMMAND WAS ONLY EVER IN SHELL HISTORY, and that let a false
# description of the corpus stand: the review header said direction rests
# on both judges calling the article SETTLES, when 274 of 290 rows are
# SHIFTS/SHIFTS and only 16 are SETTLES/SETTLES. Recovered by inspecting the
# corpus itself and verified to reproduce v5 EXACTLY -- the same 290
# event_ids and every field of every row identical; only the row order
# differs, which no fold (hashed on cluster_id) or score (joined on
# event_id) depends on.
#
# Every belief-updating result is measured on this file now, so it has to be
# rebuildable from the repo, not from someone's terminal.
#
# The flags, and which ones read the OUTCOME (p_after):
#   --want SETTLES SHIFTS     both judges give the same one        t0-only
#   --min-move 0.10                                                OUTCOME
#   --max-pre-move 0.2        on SIGNED pre_move_24h; v5 has rows   t0-only
#                             at exactly 0.2000 and none above
#   --per-cluster 2           cluster quota                        t0-only
#   --no-resolved             the endpoint-resolved filter is OFF;
#                             it was what held the corpus at 62
#   --require-judges-right    agreed direction == realised move    OUTCOME
#   --drop-resolved 0.005     p_after inside 0.005..0.995          OUTCOME
#   --exclude ...drops.json   127 hand drops, each with a reason; 115 fire
set -euo pipefail
cd "$(dirname "$0")/.."
NM="${NM:-/data/lab/prob_token/news_match}"
OUT="${OUT:-${NM}/gold_h6_obvious_v5.jsonl}"
REVIEW="${REVIEW:-/data/lab/prob_token/reports/gold_h6_obvious_v5_review.md}"
PY="${PY:-.venv/bin/python}"

"${PY}" scripts/build_gold_corpus.py \
    --splits "${NM}/split_scaled_h6_train_noladder.jsonl" \
             "${NM}/split_scaled_h6_test_noladder.jsonl" \
    --verdicts "${NM}/judge_verdicts_h6_full_noladder.jsonl" \
               "${NM}/judge_verdicts_h6_full_noladder_30ba3b.jsonl" \
    --want SETTLES SHIFTS --min-move 0.10 --max-pre-move 0.2 --per-cluster 2 \
    --no-resolved --require-judges-right --drop-resolved 0.005 \
    --exclude data_curation/gold_h6_obvious_v4_drops.json \
    --out "${OUT}" --review "${REVIEW}"
