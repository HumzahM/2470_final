"""The best no-text control, and whether the article still adds over it.

WHY THIS EXISTS. `scripts/shrink_calibration.py` reported the h6 text readout
at 0.941 "of hold" and that was read as the first thing in the market leg to
beat a trivial baseline. Both halves of that sentence were wrong:

  * `hold` (predict p_after = p_before) is NOT the best rule available to a
    forecaster who cannot read the article. A linear model on t0-only PRICE
    features beats it at every horizon -- 0.974 at h6, 0.976 at h12, 0.901 at
    h72 -- so "beats hold" describes the weakness of the control.

  * the folds were drawn on `event_id`, but the splits carry ~10 events per
    `cluster_id` (one market, overlapping news windows). Event folds put a
    near-duplicate of every scored row into its own training fold.

So this script benchmarks against the control that `hold` should have been,
and does it on cluster folds. See [[a-chosen-control-is-a-free-parameter]]:
name the information the model is adding value OVER -- here `p_before`, which
is in every prompt, plus the price history that is free to anyone -- and
obtain the best rule using only that information FROM THE DATA rather than
picking one.

THE CONTROL IS FITTED ON THE TRAIN SPLIT, not cross-fitted on test. The
splits share zero clusters, markets or question strings (verified), so a
train fit is clean and needs no folds. The text readout, by contrast, IS
cross-fitted on test, because no model predictions exist for train rows. That
asymmetry FAVOURS text: it is calibrated on the rows it is scored on and the
control is not. A text effect that does not survive that handicap is not an
effect.

WHY `pre_move_*` IS SAFE HERE. `build_events.pre_move` reads only prices at
or before t0 and returns an absolute value, so the control cannot learn the
DIRECTION of the move from it.

WHAT THE CONTROL ACTUALLY LEARNS, and why it is strong. Least squares on the
signed move fits a conditional MEAN, not a variance, and the mean it finds is
REVERSION TOWARD THE CENTRE: fitted on h72 train it predicts a p0=0.9 market
to fall 0.082 and a p0=0.1 market to rise 0.041. Most of that is an artefact
of the `moved` filter rather than a market fact. Selecting on |move| >= theta
near a boundary preferentially selects moves AWAY from the boundary, because
a large move toward it is arithmetically impossible -- a 0.9 market cannot
fall 0.05 and rise 0.05 with equal ease. The signature is clear: on the
UNFILTERED h6 test split this same control scores 0.995 of hold, against
0.974 on the moved cut.

So the control's edge, and the bar it sets for the text channel, carry the
same appendix star as every other number computed on an outcome-selected
subset. It is still the right control -- a text model has to beat what a
no-text model can exploit, artefact or not -- but "text beats hold" and "text
beats the selection-induced reversion" are different claims and only the
second one is interesting.
"""
import argparse
import json
import math
import pathlib
import random
import statistics as st
import sys
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from prob_token.scoring import kl_bernoulli  # noqa: E402

#: Matches shrink_calibration's default so the two scripts' numbers compare.
CLAMP = 1e-3


def clip(p: float, clamp: float = CLAMP) -> float:
    return min(max(p, clamp), 1 - clamp)


def brier(target: float, pred: float) -> float:
    return (target - pred) ** 2


METRICS = {"kl": kl_bernoulli, "brier": brier}


def fold_of(cluster_id, n_folds: int = 2) -> int:
    """Deterministic fold assignment BY CLUSTER.

    crc32 rather than hash() for the reason shrink_calibration gives: hash is
    salted per process, so folds would differ between two runs and a
    "replication" would be a reshuffle.

    On CLUSTER and not event: the h6 moved test split is 4,571 events over 454
    clusters. Two events in a cluster are the same market inside overlapping
    news windows, so splitting them across folds lets the fit see a
    near-duplicate of every row it scores. Folding on event_id inflated this
    control from 0.974 to 0.944 -- i.e. it manufactured most of the margin
    the text readout was then credited with closing.
    """
    return zlib.crc32(str(cluster_id).encode()) % n_folds


def features(row: dict) -> list:
    """t0-ONLY features.

    EXCLUDED DELIBERATELY: `n_follow_ups` and `burst_position`, both counted
    over the 24h AFTER t0, and `post_move_*`, which is the selection variable
    and a component of the target. A control given any of them reads the
    future and would not be a control.
    """
    p = row["p0"]
    return [
        1.0,
        p,
        p * (1.0 - p),                                     # room to move
        math.log(max(p, 1e-6) / max(1.0 - p, 1e-6)),       # logit
        row["pre24"],
        row["pre72"],
        row["nprior"],
    ]


def text_feature(row: dict) -> list:
    """The model's own update, the one quantity the control cannot have."""
    return [row["pt"] - row["p0"]]


def lstsq(X, y, ridge: float = 1e-6) -> list:
    """Ridge least squares by Gaussian elimination with partial pivoting.

    Written out rather than imported: this script is run on a login node
    against a venv that need not carry numpy, and the design matrix is 8
    columns.
    """
    if not X:
        raise ValueError("no rows to fit on")
    n = len(X[0])
    A = [[sum(r[a] * r[b] for r in X) + (ridge if a == b else 0.0)
          for b in range(n)] for a in range(n)]
    b = [sum(X[i][a] * y[i] for i in range(len(X))) for a in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        b[c], b[piv] = b[piv], b[c]
        if abs(A[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r == c:
                continue
            f = A[r][c] / A[c][c]
            for k in range(c, n):
                A[r][k] -= f * A[c][k]
            b[r] -= f * b[c]
    return [b[i] / A[i][i] if abs(A[i][i]) > 1e-12 else 0.0 for i in range(n)]


def normalise(split_row: dict, p_text=None) -> dict:
    return {
        "eid": split_row["event_id"],
        "cid": split_row["cluster_id"],
        "p0": split_row["p_before"],
        "p1": split_row["p_after"],
        "pt": p_text,
        "pre24": split_row.get("pre_move_24h") or 0.0,
        "pre72": split_row.get("pre_move_72h") or 0.0,
        "nprior": math.log1p(split_row.get("n_prior") or 0),
    }


def load(pred_path, test_path, train_path):
    split = {}
    with open(test_path) as fh:
        for line in fh:
            r = json.loads(line)
            split[r["event_id"]] = r
    with open(pred_path) as fh:
        pred = json.load(fh)
    rows, missing, unparsed = [], 0, 0
    for r in pred["rows"]:
        s = split.get(r["event_id"])
        if s is None:
            missing += 1
            continue
        if r.get("p_text") is None:
            unparsed += 1
            continue
        rows.append(normalise(s, r["p_text"]))
    train = []
    with open(train_path) as fh:
        for line in fh:
            train.append(normalise(json.loads(line)))
    return rows, train, {"missing": missing, "unparsed": unparsed,
                         "n_pred": len(pred["rows"])}


def fit_control(train, rows, clamp=CLAMP) -> dict:
    """Train-fitted, applied to test. No folds, no in-sample advantage."""
    w = lstsq([features(r) for r in train],
              [r["p1"] - r["p0"] for r in train])
    return {r["eid"]: clip(r["p0"] + sum(a * b for a, b in
                                         zip(w, features(r))), clamp)
            for r in rows}


def fit_text(rows, base=None, n_folds=2, clamp=CLAMP) -> dict:
    """Cross-fitted on test by CLUSTER.

    ``base`` None fits the text update against the move itself (the
    shrink_calibration readout, re-folded). ``base`` a control's predictions
    fits the text update against what the control LEFT OVER, which is the
    only question that matters once a control exists.
    """
    if n_folds < 2:
        raise ValueError(
            "cross-fitting needs at least 2 folds; with 1 the coefficient is "
            "fitted on the rows it scores and the result is guaranteed to "
            "beat whatever it is compared against")
    out = {}
    for f in range(n_folds):
        tr = [r for r in rows if fold_of(r["cid"], n_folds) != f]
        te = [r for r in rows if fold_of(r["cid"], n_folds) == f]
        if not tr or not te:
            continue
        if base is None:
            w = lstsq([text_feature(r) for r in tr],
                      [r["p1"] - r["p0"] for r in tr])
            for r in te:
                out[r["eid"]] = clip(r["p0"] + w[0] * (r["pt"] - r["p0"]),
                                     clamp)
        else:
            w = lstsq([text_feature(r) + [1.0] for r in tr],
                      [r["p1"] - base[r["eid"]] for r in tr])
            for r in te:
                out[r["eid"]] = clip(base[r["eid"]]
                                     + w[0] * (r["pt"] - r["p0"]) + w[1],
                                     clamp)
    return out


def fit_recalibration(rows, base, n_folds=2, clamp=CLAMP) -> dict:
    """The control plus a cross-fitted INTERCEPT, and nothing else.

    THIS, NOT THE RAW CONTROL, IS WHAT THE COMBINED FIT MUST BEAT.

    `fit_text(rows, base=control)` regresses the control's residual on
    ``[update, 1]``. That intercept recalibrates a train-fitted control on
    the test rows, and it does so whether or not the update carries any
    signal -- on the 444-cluster h6 cut it is worth 1.8 points of KL by
    itself. Comparing the combined fit to the RAW control therefore credits
    the article with a recalibration it had nothing to do with, which is how
    a 2.9-point effect was first written down as 4.7.

    The placebo diagnoses this but cannot fix it: a placebo says the gain is
    not the extra parameter, and here part of it IS the extra parameter --
    just a part that has nothing to do with the text either.
    """
    if n_folds < 2:
        raise ValueError("cross-fitting needs at least 2 folds")
    out = {}
    for f in range(n_folds):
        tr = [r for r in rows if fold_of(r["cid"], n_folds) != f]
        te = [r for r in rows if fold_of(r["cid"], n_folds) == f]
        if not tr or not te:
            continue
        w = lstsq([[1.0] for r in tr], [r["p1"] - base[r["eid"]] for r in tr])
        for r in te:
            out[r["eid"]] = clip(base[r["eid"]] + w[0], clamp)
    return out


def cluster_bootstrap(rows, a, b, metric, draws=4000, seed=0) -> tuple:
    """95% CI for mean(metric under a) - mean(metric under b), resampling
    CLUSTERS.

    Rows inside a cluster are not independent draws, so a row-level bootstrap
    understates every standard error computed on these splits. At h6 the
    row-level CI excluded zero and the cluster-level CI did not: the entire
    significance of the text effect was an artefact of treating 1,865
    correlated rows as 1,865 observations.
    """
    by = {}
    for r in rows:
        by.setdefault(r["cid"], []).append(r)
    cids = sorted(by)
    per = {c: st.mean(metric(r["p1"], a[r["eid"]])
                      - metric(r["p1"], b[r["eid"]]) for r in v)
           for c, v in by.items()}
    wt = {c: len(v) for c, v in by.items()}
    rnd = random.Random(seed)
    draw = []
    for _ in range(draws):
        pick = [cids[rnd.randrange(len(cids))] for _ in cids]
        draw.append(sum(per[c] * wt[c] for c in pick)
                    / sum(wt[c] for c in pick))
    draw.sort()
    lo = draw[int(0.025 * draws)]
    hi = draw[int(0.975 * draws) - 1]
    return lo, hi, len(cids)


def report(pred, test, train, metric_name="kl", clamp=CLAMP, draws=4000):
    metric = METRICS[metric_name]
    rows, trainrows, info = load(pred, test, train)
    if not rows:
        raise SystemExit("no rows survived the join; check --events matches "
                         "the events the predictions were produced on")
    ncl = len({r["cid"] for r in rows})
    print(f"  scored {len(rows)} of {info['n_pred']} prediction rows "
          f"({info['unparsed']} unparsed, {info['missing']} not in the split)")
    print(f"  EFFECTIVE n = {ncl} clusters, not {len(rows)} rows "
          f"({len(rows)/ncl:.1f} rows per cluster)")
    print(f"  control fitted on {len(trainrows)} train rows "
          f"({len({r['cid'] for r in trainrows})} clusters)")

    hold = {r["eid"]: clip(r["p0"], clamp) for r in rows}
    raw = {r["eid"]: clip(r["pt"], clamp) for r in rows}
    control = fit_control(trainrows, rows, clamp)
    recal = fit_recalibration(rows, control, 2, clamp)
    textonly = fit_text(rows, None, 2, clamp)
    both = fit_text(rows, control, 2, clamp)

    base = st.mean(metric(r["p1"], hold[r["eid"]]) for r in rows)
    print(f"\n  hold {metric_name.upper()} = {base:.5f}  "
          f"(everything below is a ratio to this)")
    print(f"\n  {'readout':34s} {'ratio':>7s}")
    print("  " + "-" * 44)
    for label, pr in (("hold (p_after = p_before)", hold),
                      ("raw model text", raw),
                      ("text update, shrunk", textonly),
                      ("PRICE-ONLY control (no article)", control),
                      ("  + intercept, no article (THE BAR)", recal),
                      ("price control + text update", both)):
        got = st.mean(metric(r["p1"], pr[r["eid"]]) for r in rows)
        print(f"  {label:34s} {got/base:7.3f}")

    for label, against in (("(price+text) - (price only)", control),
                           ("(price+text) - (price+intercept)  <- THE ONE "
                            "THAT COUNTS", recal)):
        lo, hi, _ = cluster_bootstrap(rows, both, against, metric, draws)
        verdict = ("SIGNIFICANT" if (lo < 0 and hi < 0) or (lo > 0 and hi > 0)
                   else "NOT significant -- the CI straddles zero")
        print(f"\n  {label}, cluster bootstrap 95% CI:")
        print(f"    [{lo/base:+.3f}, {hi/base:+.3f}]  {verdict}")

    # The placebo. Reported ALWAYS, not on request: a combined model has one
    # degree of freedom the control does not, and the only way to show the
    # gain is not that extra parameter is to destroy the article->event
    # pairing while keeping the marginal distribution of updates identical.
    # SHUFFLE THE UPDATE, NOT p_text.
    #
    # The first version of this placebo shuffled p_text across rows and then
    # built the feature as `pt - p0` as usual -- so the "random" feature was
    # (someone else's p_text) MINUS (this row's own p_before), and it still
    # carried -p0, which is genuine information about the residual the
    # control leaves behind. The placebo therefore BEAT the control (0.962
    # against 0.981 on the 444-cluster h6 cut) and looked like evidence that
    # the combined fit's gain was an artefact, when the artefact was in the
    # placebo.
    #
    # Shuffling the UPDATE gives a feature with the right marginal
    # distribution and no p0 content, which is what a placebo has to be.
    upds = [r["pt"] - r["p0"] for r in rows]
    rnd = random.Random(0)
    ratios = []
    for _ in range(10):
        rnd.shuffle(upds)
        sh = [dict(r, pt=r["p0"] + u) for r, u in zip(rows, upds)]
        shc = {r["eid"]: control[r["eid"]] for r in sh}
        pl = fit_text(sh, shc, 2, clamp)
        ratios.append(st.mean(metric(r["p1"], pl[r["eid"]]) for r in sh)
                      / base)
    print(f"\n  PLACEBO (p_text shuffled across rows, 10 draws)")
    print(f"    price + SHUFFLED text = {st.mean(ratios):.3f} "
          f"(min {min(ratios):.3f}, max {max(ratios):.3f})")
    print("    this should sit on THE BAR above (control + intercept), not "
          "on the\n    price-only ratio -- the shuffled fit gets the same "
          "free recalibration.\n    If it sits on the price+text ratio "
          "instead, the gain was the extra\n    parameter and not the "
          "article.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("predictions", help="eval_market_update --out json")
    p.add_argument("--events", required=True, help="the TEST split it was "
                   "evaluated on")
    p.add_argument("--train", required=True, help="the TRAIN split, for "
                   "fitting the control out of sample")
    p.add_argument("--metric", default="kl", choices=sorted(METRICS))
    p.add_argument("--clamp", type=float, default=CLAMP)
    p.add_argument("--draws", type=int, default=4000)
    a = p.parse_args(argv)
    report(a.predictions, a.events, a.train, a.metric, a.clamp, a.draws)


if __name__ == "__main__":
    main()
