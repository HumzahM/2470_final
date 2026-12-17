#!/usr/bin/env python3
"""Per-fold SFT and RL data on the gold corpus, both arms, one model.

THE DESIGN THIS BUILDS (decisions of 2026-11-18)
------------------------------------------------
Everything belief-updating runs on gold_h6_obvious_v5.jsonl (290 events, 233
clusters), cross-fitted: five folds on ``cluster_id``, and for each fold an
SFT and an RL run trained on the other four and scored only on that one. The
SFT is per fold too, so no stage of a fold's model ever saw its held-out
rows.

ONE CHAIN, TWO ARMS. The SFT target is a reasoning chain sampled from the
BASE model (scripts/sample_belief_reasoning.py, best of K by closeness to
p_after, the chain's OWN answer as its target -- so the text and the span
never disagree). Both arms get the IDENTICAL chain and the identical number;
they differ only in the answer span:

    baseline     ...</think> <probability>0.640</probability>
    prob_marker  ...</think> <probability><|prob|></probability>
                 with head_target 0.640 for the readout fit

That is what "even before RL" has to mean: the same reasoning, the same
supervision, and only the channel different. It is possible here, where it
was not before, because both arms START from the same base -- the marker arm
is the base plus one embedding row -- so a base-model chain is in
distribution for both. (scripts/make_market_data.py refuses to cross chains
between arms for the opposite reason: its arms began from different stage-2
models.)

THE TARGET IS CLIPPED TO [0.01, 0.99] IN BOTH ARMS: the decimal the baseline
is taught to write and the head target alike. A chain that argued its way to
0.998 is supervised as 0.990 in both, so neither arm is taught a pinned
answer the other is spared. (The head fitters clip again; it is idempotent.)

THE RL REWARD IS THE METRIC. Rows carry p_after itself, and the reward is
-KL(p_after || p) -- the quantity the gold corpus is scored on -- rather than
a Brier against a YES/NO drawn from p_after, which is what the old binary
verifier needed and adds sampling noise for nothing on a continuous target.

WHAT IS HELD OUT AND FROM WHAT
------------------------------
  eval fold f     the gold rows with fold_of(cluster) == f. Never in this
                  fold's SFT, SFT-val, or RL.
  SFT val         ~10% of the TRAINING clusters, chosen by a second hash, so
                  checkpoint and coefficient selection never look at the
                  eval fold (eval_val.jsonl holds them as eval events).
  RL train        all training-fold events, SFT-val included: RL has no
                  selection step that val would protect, and 236 prompts is
                  already few.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data.market_sft import MARKER_OUT, render_prompt  # noqa: E402
from prob_token.chat_dates import today_of, user_message  # noqa: E402
from cv_gold_corpus import fold_of  # noqa: E402

#: The SFT-target clip, 2026-11-18. The same number as
#: prob_token.heads.HEAD_TARGET_EPS by decision, not by import, because this
#: one also governs what the BASELINE is taught to write.
TARGET_EPS = 0.01
DECIMALS = 3
ARMS = ("baseline", "prob_marker")
DATA_SOURCE = "gold/market"
SPAN_OPEN, SPAN_CLOSE = "<probability>", "</probability>"


def clip_target(v: float, eps: float = TARGET_EPS) -> float:
    return round(min(max(float(v), eps), 1.0 - eps), DECIMALS)


def in_sft_val(cluster_id: str, frac: float = 0.10, seed: int = 0) -> bool:
    """A SECOND hash, independent of fold_of, so the SFT-val slice is spread
    across the training folds rather than being one of them."""
    return (zlib.crc32(f"sftval:{seed}:{cluster_id}".encode()) % 1000) < frac * 1000


def split_answer(response: str):
    """``(head, span_body)`` for the LAST answer span, or None.

    The chain must end in its answer: everything after the last closing tag
    has to be whitespace, and the reasoning has to have closed its <think>
    block, or the SFT would teach a chain that trails off or never finishes
    thinking.
    """
    i = response.rfind(SPAN_OPEN)
    j = response.rfind(SPAN_CLOSE)
    if i < 0 or j < i or response[j + len(SPAN_CLOSE):].strip():
        return None
    if "<think>" in response and "</think>" not in response[:i]:
        return None
    return response[:i], response[i + len(SPAN_OPEN):j]


def completion(head: str, arm: str, target: float) -> str:
    body = f"{target:.{DECIMALS}f}" if arm == "baseline" else MARKER_OUT
    return f"{head}{SPAN_OPEN}{body}{SPAN_CLOSE}"


def build(gold_rows, chains, *, folds=5, fold_seed=0, val_frac=0.10):
    """``(per_fold, report)``. Pure: no I/O, so it can be tested."""
    by_id = {r["event_id"]: r for r in gold_rows}
    report = {"gold": len(gold_rows), "chains": len(chains),
              "no_chain": 0, "unfinished": 0, "prompt_mismatch": 0,
              "clipped": 0}
    ex = {}
    for eid, ev in by_id.items():
        c = chains.get(eid)
        if c is None:
            report["no_chain"] += 1
            continue
        # THE PROMPT MUST BE THE ONE THE CHAIN WAS SAMPLED UNDER, for the
        # baseline arm whose prompt it is. A mismatch means the chain answers
        # a different question than the SFT pairs it with.
        if c["prompt"] != render_prompt(ev, "baseline"):
            report["prompt_mismatch"] += 1
            continue
        parts = split_answer(c["response"])
        if parts is None:
            report["unfinished"] += 1
            continue
        head, _ = parts
        t = clip_target(c["head_target"])
        report["clipped"] += t != round(float(c["head_target"]), DECIMALS)
        ex[eid] = {"ev": ev, "head": head, "target": t}

    per_fold = {}
    for f in range(folds):
        held = [e for e in by_id if fold_of(by_id[e]["cluster_id"], folds,
                                            fold_seed) == f]
        train = [e for e in ex if fold_of(ex[e]["ev"]["cluster_id"], folds,
                                          fold_seed) != f]
        held_c = {by_id[e]["cluster_id"] for e in held}
        train_c = {ex[e]["ev"]["cluster_id"] for e in train}
        if held_c & train_c:
            raise RuntimeError(f"fold {f}: {len(held_c & train_c)} clusters on "
                               "both sides; the folds leak")
        sft_val = [e for e in train
                   if in_sft_val(ex[e]["ev"]["cluster_id"], val_frac)]
        sft_tr = [e for e in train if e not in set(sft_val)]
        per_fold[f] = {"held": sorted(held), "train": sorted(train),
                       "sft_train": sorted(sft_tr), "sft_val": sorted(sft_val)}
    return ex, per_fold, report


def sft_rows(ex, ids, arm):
    out = []
    for e in ids:
        x = ex[e]
        out.append({
            "prompt": render_prompt(x["ev"], arm),
            "today": today_of(x["ev"]),
            "response": completion(x["head"], arm, x["target"]),
            "event_id": e, "cluster_id": x["ev"]["cluster_id"],
            "p_before": x["ev"]["p_before"], "p_after": x["ev"]["p_after"],
            # Every name a head fitter reads, all the SAME clipped number:
            # fit_prob_head wants target_bucket, fit_head_joint
            # exact_posterior, and the chain convention is head_target.
            "head_target": x["target"], "exact_posterior": x["target"],
            "original_probability": x["target"],
            "target_bucket": int(round(x["target"] * 1000)),
            "target": x["target"],
        })
    return out


def rl_rows(ex, ids, arm, fold):
    out = []
    for i, e in enumerate(ids):
        ev = ex[e]["ev"]
        out.append({
            "data_source": DATA_SOURCE,
            # The event's date rides in the message: VeRL renders the
            # template with one global kwargs dict (prob_token.chat_dates).
            "prompt": [user_message(render_prompt(ev, arm), today_of(ev))],
            "ability": "forecasting",
            "reward_model": {"style": "rule",
                             "ground_truth": f"{float(ev['p_after']):.6f}"},
            "extra_info": {"split": "train", "index": i, "fold": fold,
                           "event_id": e, "cluster_id": ev["cluster_id"],
                           "p_before": float(ev["p_before"]),
                           "p_after": float(ev["p_after"])},
        })
    return out


# ------------------------------------------------- all-K candidates (variants)

def candidate_answer(response: str):
    """A candidate's OWN number: the float in its last answer span, or None."""
    parts = split_answer(response)
    if parts is None:
        return None
    try:
        v = float(parts[1].strip())
    except ValueError:
        return None
    return v if 0.0 <= v <= 1.0 else None


def candidates_from_raw(raw_lines, gold_by) -> dict:
    """``{event_id: [{"head", "own", "response"}]}``, finished readable ones only."""
    out = {}
    for line in raw_lines:
        if not line.strip():
            continue
        r = json.loads(line)
        e = r["event_id"]
        if e not in gold_by:
            continue
        own = candidate_answer(r["text"])
        if own is None:
            continue
        out.setdefault(e, []).append({"head": split_answer(r["text"])[0],
                                      "own": own, "response": r["text"]})
    return out


def pick(cands, event_id: str, *, select: str, p_after: float, seed: int = 0):
    """One candidate per event: ``best`` (closest to p_after, the original
    rule) or ``random`` (seeded per event, no look at the outcome)."""
    if select == "best":
        return min(cands, key=lambda c: abs(c["own"] - p_after))
    if select == "random":
        return cands[zlib.crc32(f"{event_id}:{seed}".encode()) % len(cands)]
    raise ValueError(select)


def head_rows(gold_by, cands, ids, target: str):
    """Marker-arm rows over EVERY candidate of ``ids``. ``target`` is ``own``
    (the number that chain wrote) or ``truth`` (the event's p_after)."""
    out = []
    for e in ids:
        ev = gold_by[e]
        for k, c in enumerate(cands.get(e, [])):
            t = clip_target(c["own"] if target == "own" else float(ev["p_after"]))
            out.append({
                "prompt": render_prompt(ev, "prob_marker"),
                "today": today_of(ev),
                "response": completion(c["head"], "prob_marker", t),
                "event_id": e, "cluster_id": ev["cluster_id"], "candidate": k,
                "p_before": ev["p_before"], "p_after": ev["p_after"],
                "own": clip_target(c["own"]),
                "head_target": t, "exact_posterior": t, "original_probability": t,
                "target_bucket": int(round(t * 1000)), "target": t,
            })
    return out


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", required=True)
    ap.add_argument("--chains", required=True,
                    help="base-model chains, ARM=baseline, from "
                         "sample_belief_reasoning.py")
    ap.add_argument("--out-dir", required=True,
                    help="writes fold{0..4}/ under here")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--raw", default=None,
                    help="every candidate (sample_belief_reasoning --dump-raw). "
                         "With it, the SFT chain is chosen by --select, and "
                         "each fold also gets head_rows_{own,truth}.jsonl and "
                         "readout_heldout.jsonl over ALL candidates")
    ap.add_argument("--select", choices=("best", "random"), default="best")
    ap.add_argument("--select-seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.select != "best" and not a.raw:
        raise SystemExit("FATAL: --select random needs --raw (the chains file "
                         "holds only the best candidate)")
    import pandas as pd

    gold_p, chain_p = pathlib.Path(a.gold), pathlib.Path(a.chains)
    gold = [json.loads(l) for l in gold_p.open() if l.strip()]
    chains = {}
    for l in chain_p.open():
        if l.strip():
            c = json.loads(l)
            if c.get("arm") != "baseline":
                raise SystemExit(f"FATAL: {chain_p} holds arm={c.get('arm')!r} "
                                 "chains; both arms are built from the base "
                                 "model's BASELINE-arm chains")
            chains[c["event_id"]] = c
    cands = {}
    if a.raw:
        gold_by0 = {r["event_id"]: r for r in gold}
        cands = candidates_from_raw(pathlib.Path(a.raw).open(), gold_by0)
        n = [len(v) for v in cands.values()]
        print(f"raw: {sum(n)} readable candidates over {len(cands)} events "
              f"(min {min(n)}, max {max(n)} per event)")
        chains = {}
        for e, cs in cands.items():
            c = pick(cs, e, select=a.select, p_after=float(gold_by0[e]["p_after"]),
                     seed=a.select_seed)
            chains[e] = {"event_id": e, "arm": "baseline",
                         "prompt": render_prompt(gold_by0[e], "baseline"),
                         "response": c["response"], "head_target": c["own"]}
    ex, folds, report = build(gold, chains, folds=a.folds,
                              fold_seed=a.fold_seed, val_frac=a.val_frac)
    print(f"gold {report['gold']}  chains {report['chains']}  usable {len(ex)}")
    for k in ("no_chain", "unfinished", "prompt_mismatch", "clipped"):
        print(f"  {k:<16} {report[k]}")
    if not ex:
        raise SystemExit("FATAL: no usable examples")

    out = pathlib.Path(a.out_dir)
    gold_by = {r["event_id"]: r for r in gold}
    for f, sp in folds.items():
        d = out / f"fold{f}"
        d.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:
            for name, ids in (("", sp["sft_train"]), ("_val", sp["sft_val"])):
                rows = sft_rows(ex, ids, arm)
                # "today": the event's date, which a dated template (Llama,
                # gpt-oss; prob_token.chat_dates) renders. Dropped here before
                # 2026-12-01, so the SFT saw Llama's stock 26 Jul 2024.
                pd.DataFrame([{"prompt": r["prompt"], "response": r["response"],
                               "today": r.get("today")}
                              for r in rows]).to_parquet(
                    d / f"sft_{arm}{name}.parquet", index=False)
                with (d / f"sft_{arm}{name}.jsonl").open("w") as fh:
                    for r in rows:
                        fh.write(json.dumps(r) + "\n")
            pd.DataFrame(rl_rows(ex, sp["train"], arm, f)).to_parquet(
                d / f"rl_{arm}.parquet", index=False)
        with (d / "eval_heldout.jsonl").open("w") as fh:
            for e in sp["held"]:
                fh.write(json.dumps(gold_by[e]) + "\n")
        # The SFT-val events in the eval's format: what a hyperparameter (the
        # head-loss coefficient) is selected on, never the held-out fold.
        with (d / "eval_val.jsonl").open("w") as fh:
            for e in sp["sft_val"]:
                fh.write(json.dumps(gold_by[e]) + "\n")
        if cands:
            for tgt in ("own", "truth"):
                with (d / f"head_rows_{tgt}.jsonl").open("w") as fh:
                    for r in head_rows(gold_by, cands, sp["train"], tgt):
                        fh.write(json.dumps(r) + "\n")
            with (d / "readout_heldout.jsonl").open("w") as fh:
                for r in head_rows(gold_by, cands, sp["held"], "own"):
                    fh.write(json.dumps(r) + "\n")
        manifest = {
            "select": a.select, "select_seed": a.select_seed,
            "raw": a.raw,
            "fold": f, "folds": a.folds, "fold_seed": a.fold_seed,
            "target_eps": TARGET_EPS, "reward": "-KL(p_after || p)",
            "gold": str(gold_p), "gold_sha": _sha(gold_p),
            "chains": str(chain_p), "chains_sha": _sha(chain_p),
            "n": {k: len(v) for k, v in sp.items()},
            "clusters": {k: len({gold_by[e]["cluster_id"] for e in v})
                         for k, v in sp.items()},
            "build_report": report,
        }
        (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print(f"fold {f}: held {manifest['n']['held']} ({manifest['clusters']['held']} cl)  "
              f"sft {manifest['n']['sft_train']}+{manifest['n']['sft_val']} val  "
              f"rl {manifest['n']['train']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
