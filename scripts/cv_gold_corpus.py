"""5-fold cross-validated readout on the hand-read gold corpus.

WHY NOT THE HARNESS SPLIT. The gold corpus is 290 events over 233 clusters,
split 235/55 by the harness. 55 test clusters resolves essentially nothing --
at ~450 clusters a cluster bootstrap resolves KL effects of about 7%, and 55
is far worse than that. Cross-validating over all 233 uses every cluster as a
held-out row exactly once, which is the only way to get a usable n out of a
corpus this size.

WHAT MAKES THAT LEGITIMATE HERE, and what does not:

  * SAFE for an UNTRAINED model. Nothing is fitted on the model; the folds
    exist only to fit the CONTROL and the recalibration intercept, and each
    is fitted on 4/5 of the clusters and applied to the fifth.

  * NOT SAFE for a model that was trained on market data. 235 of the 290 rows
    sit on the harness TRAIN side, so a trained model has seen them. CV
    cannot repair that -- see [[reuse-the-harness-split-not-your-own]], whose
    HELD_OUT_AGAINST guard joins on question signature. For a trained model,
    score the 55 test-side rows and quote the cluster count, or do not use
    this corpus at all.

FOLDS ARE ON cluster_id, verified sufficient. In this corpus no question
signature and no market_id spans more than one cluster (249 signatures, 233
clusters, max 2 rows per cluster), so a cluster fold leaks nothing. That is a
property of THIS corpus, re-checked at load, not a general fact: the full h6
splits do have markets recurring across clusters.

SEEDS. ``--seeds`` repeats the FOLD ASSIGNMENT, not the generation. It is
free -- the same model outputs are re-partitioned -- and it measures how much
of the readout is an artefact of one lucky partition. It does NOT address the
measurement noise floor, which is four points of KL and needs repeated
GENERATION (`--samples K --temperature >0` on the eval, 5x the GPU). Do not
read a spread across fold seeds as a confidence interval on the model.

TWO CONTROLS, and the bar is the stronger one.

  within   fitted on 4/5 of the gold clusters, ~186 clusters per fit.
  harness  fitted on the harness TRAIN split with every gold cluster
           removed, which is thousands of clusters instead of 186.

The within-corpus control is the weaker of the two purely because it is
fitted on less data, and a weak control flatters the text. Report both; quote
the harness one. Then add the cross-fitted INTERCEPT on top, because that is
what the combined fit has to beat -- on the 444-cluster h6 cut the intercept
alone was worth 1.8 points of KL, and comparing against the raw control once
credited the article with 4.7 points of an effect that was 2.9.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import statistics as st
import sys
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from price_only_control import (  # noqa: E402
    CLAMP, METRICS, clip, cluster_bootstrap, features, lstsq, normalise,
    text_feature,
)


def fold_of(cluster_id, n_folds: int, seed: int = 0) -> int:
    """Deterministic fold, BY CLUSTER, varying with ``seed``.

    crc32 over "seed:cid" rather than `hash()`: hash is salted per process,
    so two runs would disagree and a "replication" would be a reshuffle.
    """
    return zlib.crc32(f"{seed}:{cluster_id}".encode()) % n_folds


def check_fold_safety(rows) -> dict:
    """Does anything other than `cluster_id` tie two rows together?

    Checked rather than assumed. If a market or a question signature spans
    two clusters, a cluster fold puts related rows on both sides of the
    boundary and the control is fitted on a near-duplicate of a row it
    scores -- the exact error that once turned a 0.974 control into 0.944.
    """
    by_q, by_m = collections.defaultdict(set), collections.defaultdict(set)
    for r in rows:
        by_q[r["qsig"]].add(r["cid"])
        by_m[r["mid"]].add(r["cid"])
    bad_q = {q: c for q, c in by_q.items() if len(c) > 1}
    bad_m = {m: c for m, c in by_m.items() if len(c) > 1}
    return {"questions_spanning_clusters": len(bad_q),
            "markets_spanning_clusters": len(bad_m),
            "examples": [sorted(c) for c in list(bad_q.values())[:3]]}


def qsig(q: str) -> str:
    import hashlib
    import re
    return hashlib.sha1(
        re.sub(r"\s+", " ", (q or "").strip().lower()).encode()
    ).hexdigest()[:12]


def load_gold(gold_path, pred_path=None):
    """Gold rows, joined to model predictions when they exist."""
    gold = {}
    with open(gold_path) as fh:
        for line in fh:
            e = json.loads(line)
            r = normalise(e)
            r["qsig"] = qsig(e.get("question"))
            r["mid"] = str(e.get("market_id"))
            r["split"] = e.get("gold_split", "?")
            gold[e["event_id"]] = r
    info = {"gold": len(gold)}
    if pred_path:
        pred = json.loads(pathlib.Path(pred_path).read_text())
        seen, unparsed = 0, 0
        for p in pred["rows"]:
            r = gold.get(p["event_id"])
            if r is None:
                continue
            if p.get("p_text") is None:
                unparsed += 1
                continue
            r["pt"] = p["p_text"]
            seen += 1
        info.update(matched=seen, unparsed=unparsed,
                    n_pred=len(pred["rows"]))
        # A row with no prediction cannot be scored on the text arms, and
        # silently keeping it would score `hold` on a different row set than
        # the model -- the comparison has to run on one set of rows.
        gold = {k: v for k, v in gold.items() if v.get("pt") is not None}
        info["scored"] = len(gold)
    return list(gold.values()), info


def fit_harness_control(train_paths, gold_rows, clamp=CLAMP):
    """Control fitted on harness TRAIN with every gold cluster removed.

    The exclusion is the whole point: the gold corpus spans both sides of the
    harness split, so fitting on train unfiltered would fit on 235 of the
    rows being scored.
    """
    drop = {r["cid"] for r in gold_rows}
    tr, kept, skipped = [], 0, 0
    for p in train_paths:
        with open(p) as fh:
            for line in fh:
                e = json.loads(line)
                if e["cluster_id"] in drop:
                    skipped += 1
                    continue
                tr.append(normalise(e))
                kept += 1
    if not tr:
        raise SystemExit("harness control has no rows to fit on")
    w = lstsq([features(r) for r in tr], [r["p1"] - r["p0"] for r in tr])
    pred = {r["eid"]: clip(r["p0"] + sum(a * b for a, b in
                                         zip(w, features(r))), clamp)
            for r in gold_rows}
    return pred, {"fit_rows": kept, "fit_clusters": len({r["cid"] for r in tr}),
                  "gold_rows_excluded": skipped}


def cv_predict(rows, n_folds, seed, clamp=CLAMP):
    """Within-corpus control, its recalibrated form, and the combined fit.

    Everything here is fitted on 4 folds and applied to the fifth, so the
    control and the text arm carry the SAME handicap. That is a change from
    `price_only_control`, where the control was train-fitted and only the
    text arm was cross-fitted -- an asymmetry that favoured text. With no
    train split left, symmetry is the honest choice, and it is a stronger
    test of text than the old setup, not a weaker one.
    """
    ctl, recal, comb = {}, {}, {}
    has_text = all(r.get("pt") is not None for r in rows)
    for f in range(n_folds):
        tr = [r for r in rows if fold_of(r["cid"], n_folds, seed) != f]
        te = [r for r in rows if fold_of(r["cid"], n_folds, seed) == f]
        if not tr or not te:
            continue
        w = lstsq([features(r) for r in tr], [r["p1"] - r["p0"] for r in tr])
        for r in te:
            ctl[r["eid"]] = clip(
                r["p0"] + sum(a * b for a, b in zip(w, features(r))), clamp)
        # the intercept, on the control's residual over the SAME training folds
        b = lstsq([[1.0] for r in tr],
                  [r["p1"] - clip(r["p0"] + sum(a * c for a, c in
                                                zip(w, features(r))), clamp)
                   for r in tr])
        for r in te:
            recal[r["eid"]] = clip(ctl[r["eid"]] + b[0], clamp)
        if has_text:
            wt = lstsq([text_feature(r) + [1.0] for r in tr],
                       [r["p1"] - clip(r["p0"] + sum(a * c for a, c in
                                                     zip(w, features(r))),
                                       clamp) for r in tr])
            for r in te:
                comb[r["eid"]] = clip(
                    ctl[r["eid"]] + wt[0] * (r["pt"] - r["p0"]) + wt[1], clamp)
    return ctl, recal, (comb if has_text else None)


def score(rows, pred, metric):
    return st.mean(metric(r["p1"], pred[r["eid"]]) for r in rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", default="",
                    help="eval_market_update.py output; omit to report the "
                         "controls alone, which needs no GPU")
    ap.add_argument("--harness-train", nargs="*", default=[],
                    help="harness train split(s) for the STRONGER control, "
                         "fitted with every gold cluster removed")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5,
                    help="fold-assignment seeds. Free: it re-partitions the "
                         "same model outputs. NOT a confidence interval on "
                         "the model -- that needs repeated generation.")
    ap.add_argument("--metric", choices=sorted(METRICS), default="kl")
    ap.add_argument("--draws", type=int, default=4000)
    a = ap.parse_args(argv)
    if a.folds < 2:
        raise SystemExit("cross-fitting needs at least 2 folds; with 1 the "
                         "fit is scored on the rows it was fitted on")
    metric = METRICS[a.metric]

    rows, info = load_gold(a.gold, a.pred or None)
    if not rows:
        raise SystemExit("no rows survived the join; check --pred matches "
                         "--gold")
    print(f"{len(rows)} rows  {len({r['cid'] for r in rows})} clusters  "
          f"{info}")
    print("  split:", dict(collections.Counter(r["split"] for r in rows)))

    safety = check_fold_safety(rows)
    print(f"  fold safety: {safety['questions_spanning_clusters']} questions "
          f"and {safety['markets_spanning_clusters']} markets span >1 cluster")
    if safety["questions_spanning_clusters"] or safety["markets_spanning_clusters"]:
        print("  WARNING: cluster folds LEAK on this corpus. Group the folds "
              "by question signature instead before trusting anything below.")

    hold = {r["eid"]: clip(r["p0"]) for r in rows}
    h = score(rows, hold, metric)
    print(f"\nhold {a.metric} = {h:.4f}  (every ratio below is /hold)")

    has_text = all(r.get("pt") is not None for r in rows)
    if not has_text:
        print("  no --pred: reporting controls only")

    if a.harness_train:
        hc, hinfo = fit_harness_control(a.harness_train, rows)
        print(f"\nHARNESS-FITTED CONTROL  ({hinfo['fit_clusters']:,} clusters, "
              f"{hinfo['gold_rows_excluded']} gold rows excluded from the fit)")
        print(f"  control/hold = {score(rows, hc, metric)/h:.4f}")

    print(f"\n{a.folds}-FOLD CV, {a.seeds} fold seeds")
    hdr = f"  {'seed':>4} {'control':>9} {'+intercept':>11}"
    if has_text:
        hdr += f" {'combined':>9} {'raw':>9}"
    print(hdr)
    agg = collections.defaultdict(list)
    last = {}
    for s in range(a.seeds):
        ctl, recal, comb = cv_predict(rows, a.folds, s)
        line = f"  {s:>4} {score(rows, ctl, metric)/h:>9.4f} " \
               f"{score(rows, recal, metric)/h:>11.4f}"
        agg["control"].append(score(rows, ctl, metric) / h)
        agg["recal"].append(score(rows, recal, metric) / h)
        if has_text:
            raw = {r["eid"]: clip(r["pt"]) for r in rows}
            line += f" {score(rows, comb, metric)/h:>9.4f} " \
                    f"{score(rows, raw, metric)/h:>9.4f}"
            agg["combined"].append(score(rows, comb, metric) / h)
            agg["raw"].append(score(rows, raw, metric) / h)
        print(line)
        last = {"ctl": ctl, "recal": recal, "comb": comb}
    print()
    for k, v in agg.items():
        spread = max(v) - min(v)
        print(f"  {k:9s} mean {st.mean(v):.4f}  spread over fold seeds "
              f"{spread:.4f}" + ("   <- partition noise alone" if spread else ""))

    if has_text:
        raw = {r["eid"]: clip(r["pt"]) for r in rows}
        print(f"\nCLUSTER BOOTSTRAP, {a.draws:,} draws, seed-0 folds")
        for label, b in (("raw - hold", hold),
                         ("combined - (control+intercept)", last["recal"])):
            arm = raw if label.startswith("raw") else last["comb"]
            lo, hi, ncl = cluster_bootstrap(rows, arm, b, metric,
                                            draws=a.draws)
            sig = "SIG" if (lo > 0) == (hi > 0) else "n.s."
            print(f"  {label:32s} [{lo:+.4f},{hi:+.4f}] {sig}  "
                  f"({ncl} clusters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
