#!/usr/bin/env python3
"""Forecasting data on resolved Kalshi + Polymarket markets, in the gold-fold layout.

Two steps, because the SFT chains come from each model in between:

  events   the questions (scripts/market_questions.py's markets.jsonl), split
           train / val / test (model-independent), written as rows the chain
           sampler and the eval read like gold events:
               data/binary_questions/questions_{train,val,test}.jsonl
  folds    one model's SFT / RL / eval files from its raw chains, as
           data/binary_folds/<BASE>/fold0/ -- the same names the gold launchers
           stage, so slurm_base_chain.sh TASK=binary runs them unchanged.

THE SPLIT (data.binary.split_of). By resolution date: train resolves before
--val-start (2025-07-01), val before --test-start (2025-12-01), test after.
Val and test questions must also be ASKED on or after --val-start, after every
training outcome; the rest are purged. Every val/test question is therefore
asked after all four models' training cutoffs.

  test   eval_heldout.jsonl: never trained on, never selected on.
  val    eval_val.jsonl and the SFT's val loss; head-fit rows for the probe's
         read-out split. Not in RL, so it stays clean for any selection.
  train  SFT chains, RL prompts, and the frozen head's training rows.

A ROW. ``question_prompt`` is upstream's binary prompt (data.binary) over the
market's title and resolution text, dated the forecast date; build_prompt serves
it with the arm's one-sentence swap. ``p_after`` is the outcome (0 or 1),
``p_before`` the TRAIN base rate -- the no-information forecast, which the eval
reports as its hold and the reward falls back to when nothing parses -- and
``p_market`` the market's price on the forecast date, the benchmark.
``forecast_date`` (the day after the market opened) fills dated chat
templates. RL rows set ``reward: brier``: the prompt tells the model it is
scored by Brier, and the reward agrees.

THE SFT CHAIN is one RANDOM finished candidate per question (seeded), and its
target is the chain's OWN number. Choosing the candidate nearest the outcome
-- the gold task's best-of-k -- would select for confident answers on a 0/1
target and teach overconfidence. Both arms get the identical chain; only the
answer span differs.

    python scripts/make_binary_data.py events --markets data/market_questions/markets.jsonl --out data/binary_questions
    python scripts/make_binary_data.py folds --questions data/binary_questions \\
        --chains-raw <raw candidates jsonl> --out data/binary_folds/<BASE>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data.binary import base_rate_floor, load_markets, load_metaculus, split_of  # noqa: E402
from data.market_sft import DATA_SOURCE, render_prompt  # noqa: E402
from make_gold_fold_data import (ARMS, candidates_from_raw, clip_target,  # noqa: E402
                                 completion, head_rows, pick, sft_rows)
from prob_token.chat_dates import today_of, user_message  # noqa: E402

SPLITS = ("train", "val", "test")


def question_row(q, split: str, base_rate: float) -> dict:
    prefix = "mb-" if q.venue == "metaculus" else "mk-"
    qid = prefix + hashlib.sha1(f"{q.venue}:{q.id}".encode()).hexdigest()[:12]
    return {"event_id": qid, "cluster_id": qid, "split": split,
            "venue": q.venue, "market_id": q.id,
            "question": q.title, "question_prompt": q.prompt(),
            "forecast_date": q.forecast_date, "resolve_date": q.close[:10],
            "p_before": round(base_rate, 3), "p_after": float(q.outcome),
            "p_market": q.day1}


def drop_cross_split_series(by: dict[str, list]) -> int:
    """Drop every question whose signature (market_clusters.signature: dates,
    numbers and filler removed) occurs in more than one split -- "X by Sep" in
    train and "X by Oct" in test. The eval's held-out guard joins on the same
    signature and refuses to score otherwise. Repeats inside one split stay."""
    from market_clusters import signature

    splits_of: dict[str, set[str]] = {}
    for s, qs in by.items():
        for q in qs:
            splits_of.setdefault(signature(q.title), set()).add(s)
    dropped = 0
    for s in by:
        keep = [q for q in by[s] if len(splits_of[signature(q.title)]) == 1]
        dropped += len(by[s]) - len(keep)
        by[s] = keep
    return dropped


def events(a) -> int:
    if bool(a.markets) == bool(a.metaculus):
        raise SystemExit("give exactly one of --markets or --metaculus")
    # Metaculus: test from 2024-07-01, the dataset's own cut (after every
    # model's cutoff, Qwen3's included); val from 2023-10-01 so the purge
    # leaves enough val questions to select RL checkpoints on (~360).
    a.val_start = a.val_start or ("2023-10-01" if a.metaculus else "2025-07-01")
    a.test_start = a.test_start or ("2024-07-01" if a.metaculus else "2025-12-01")
    if a.metaculus:
        qs, load_counts = load_metaculus(a.metaculus)
    else:
        qs, load_counts = load_markets(a.markets), {}
    by = {s: [] for s in SPLITS}
    purged = 0
    for q in qs:
        s = split_of(q, a.val_start, a.test_start)
        if s is None:
            purged += 1
        else:
            by[s].append(q)
    cross = drop_cross_split_series(by)
    rate, _ = base_rate_floor(q.outcome for q in by["train"])
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": a.metaculus or a.markets, "load": load_counts,
                "val_start": a.val_start, "test_start": a.test_start,
                "purged_asked_before_val_start": purged, "cross_split_series_dropped": cross,
                "train_base_rate": rate, "splits": {}}
    for split in SPLITS:
        rows = by[split]
        with (out / f"questions_{split}.jsonl").open("w") as fh:
            for q in rows:
                fh.write(json.dumps(question_row(q, split, rate)) + "\n")
        r, f = base_rate_floor(q.outcome for q in rows)
        venues = {v: sum(q.venue == v for q in rows) for v in sorted({q.venue for q in rows})}
        const = sum((rate - q.outcome) ** 2 for q in rows) / len(rows)
        info = {"n": len(rows), **venues, "base_rate": r, "train_rate_brier": const}
        line = f"{split:5s} n={len(rows):5d} {venues}  yes {r:.3f}  train-rate Brier {const:.4f}"
        if all(q.day1 is not None for q in rows):
            info["market_day1_brier"] = sum((q.day1 - q.outcome) ** 2 for q in rows) / len(rows)
            line += f"  market day-1 Brier {info['market_day1_brier']:.4f}"
        manifest["splits"][split] = info
        print(line)
    print(f"load: {load_counts}")
    print(f"purged (asked before {a.val_start}, resolved after): {purged}")
    print(f"cross-split series dropped: {cross}")
    with (out / "questions_trainval.jsonl").open("w") as fh:
        for split in ("train", "val"):
            fh.write((out / f"questions_{split}.jsonl").read_text())
    if a.metaculus:
        # The untrained eval's name comes from its events file; a distinct one
        # keeps it apart from the market set's "questions_test" eval.
        (out / "metaculus_test.jsonl").write_text((out / "questions_test.jsonl").read_text())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return 0


def rl_rows(ex, ids, arm):
    out = []
    for i, e in enumerate(ids):
        ev = ex[e]["ev"]
        out.append({
            "data_source": DATA_SOURCE,
            "prompt": [user_message(render_prompt(ev, arm), today_of(ev))],
            "ability": "forecasting",
            "reward_model": {"style": "rule", "ground_truth": f"{float(ev['p_after']):.6f}"},
            "extra_info": {"split": "train", "index": i, "fold": 0,
                           "event_id": e, "cluster_id": ev["cluster_id"],
                           "p_before": float(ev["p_before"]),
                           "p_after": float(ev["p_after"]), "reward": "brier"},
        })
    return out


def fit_candidates(cands: dict, by: dict, tokenizer: str, max_tokens: int):
    """Keep the candidates whose longest rendered SFT row fits ``max_tokens``.

    The SFT trainer refuses an over-length row rather than truncate it, and a
    few long chains (Qwen's think blocks, gpt-oss's analysis channel) on long
    Metaculus backgrounds exceed 8192. A question whose every candidate is too
    long drops out. The length never looks at the outcome, and the random pick
    then runs over the survivors. The chat template's overhead is covered by a
    fixed 256-token margin.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer)
    budget = max_tokens - 256
    out, dropped = {}, 0
    for e, cs in cands.items():
        ev = by[e]
        keep = []
        for c in cs:
            n = max(len(tok(render_prompt(ev, arm) + completion(c["head"], arm, clip_target(c["own"])))["input_ids"])
                    for arm in ARMS)
            if n <= budget:
                keep.append(c)
            else:
                dropped += 1
        if keep:
            out[e] = keep
    return out, dropped


def folds(a) -> int:
    import pandas as pd

    qdir = pathlib.Path(a.questions)
    rows = {s: [json.loads(l) for l in open(qdir / f"questions_{s}.jsonl") if l.strip()]
            for s in SPLITS}
    by = {r["event_id"]: r for s in SPLITS for r in rows[s]}
    cands = candidates_from_raw(open(a.chains_raw), {e: by[e] for s in ("train", "val")
                                                     for e in (r["event_id"] for r in rows[s])})
    if a.tokenizer:
        cands, dropped = fit_candidates(cands, by, a.tokenizer, a.max_tokens)
        print(f"dropped {dropped} candidate chains over {a.max_tokens} tokens")
    ex = {}
    for s in ("train", "val"):
        for ev in rows[s]:
            cs = cands.get(ev["event_id"])
            if not cs:
                continue
            c = pick(cs, ev["event_id"], select="random", p_after=ev["p_after"], seed=a.seed)
            ex[ev["event_id"]] = {"ev": ev, "head": c["head"], "target": clip_target(c["own"])}
    ids = {s: [r["event_id"] for r in rows[s] if r["event_id"] in ex] for s in ("train", "val")}
    for s in ("train", "val"):
        print(f"{s}: {len(ids[s])} of {len(rows[s])} questions have a finished chain")
    if not ids["train"]:
        raise SystemExit("FATAL: no usable training chains")

    d = pathlib.Path(a.out) / "fold0"
    d.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        for name, split in (("", "train"), ("_val", "val")):
            srows = sft_rows(ex, ids[split], arm)
            pd.DataFrame([{"prompt": r["prompt"], "response": r["response"], "today": r.get("today")}
                          for r in srows]).to_parquet(d / f"sft_{arm}{name}.parquet", index=False)
            with (d / f"sft_{arm}{name}.jsonl").open("w") as fh:
                for r in srows:
                    fh.write(json.dumps(r) + "\n")
        pd.DataFrame(rl_rows(ex, ids["train"], arm)).to_parquet(d / f"rl_{arm}.parquet", index=False)
    for name, split in (("eval_heldout", "test"), ("eval_val", "val")):
        with (d / f"{name}.jsonl").open("w") as fh:
            for r in rows[split]:
                fh.write(json.dumps(r) + "\n")
    # The head probe's training rows (every candidate of a train question,
    # target = the outcome) and its read-out split (val, never test).
    for fname, split, tgt in (("head_rows_truth.jsonl", "train", "truth"),
                              ("head_rows_own.jsonl", "train", "own"),
                              ("readout_heldout.jsonl", "val", "own")):
        with (d / fname).open("w") as fh:
            for r in head_rows(by, cands, ids[split], tgt):
                fh.write(json.dumps(r) + "\n")
    manifest = {"task": "binary", "questions": str(qdir), "chains_raw": a.chains_raw,
                "select": "random", "seed": a.seed, "max_tokens": a.max_tokens if a.tokenizer else None, "reward": "-(p - y)^2",
                "n": {"sft_train": len(ids["train"]), "sft_val": len(ids["val"]),
                      "train": len(ids["train"]), "held": len(rows["test"]),
                      "val_events": len(rows["val"])}}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {d}: {manifest['n']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("events")
    e.add_argument("--metaculus", help="metaculus-binary parquet (the main forecasting set)")
    e.add_argument("--markets", help="scripts/market_questions.py merge output")
    e.add_argument("--out", required=True)
    e.add_argument("--val-start", help="default: Metaculus 2023-10-01, markets 2025-07-01")
    e.add_argument("--test-start", help="default: Metaculus 2024-07-01, markets 2025-12-01")
    f = sub.add_parser("folds")
    f.add_argument("--questions", required=True, help="the events step's output dir")
    f.add_argument("--chains-raw", required=True, help="sampler --dump-raw output for train+val")
    f.add_argument("--out", required=True, help="data/binary_folds/<BASE>")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--tokenizer", help="the model's dir; drop candidate chains over --max-tokens")
    f.add_argument("--max-tokens", type=int, default=8192, help="the SFT max_length (default 8192)")
    a = ap.parse_args(argv)
    return {"events": events, "folds": folds}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
