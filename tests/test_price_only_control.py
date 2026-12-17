"""Tests for scripts/price_only_control.py.

The load-by-path dance matches tests/test_shrink_calibration.py: scripts/ is
not a package, so the module is imported from its file.
"""
import importlib.util
import json
import math
import pathlib
import random
import statistics as st

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "price_only_control", ROOT / "scripts" / "price_only_control.py")
poc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(poc)

KL = poc.METRICS["kl"]


def row(eid, cid, p0, p1, pt=None, pre24=0.0, pre72=0.0, nprior=0.0):
    return {"eid": eid, "cid": cid, "p0": p0, "p1": p1, "pt": pt,
            "pre24": pre24, "pre72": pre72, "nprior": nprior}


def noise(n=900, clusters=150, seed=0):
    """Moves independent of every feature AND of the text update."""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        p0 = rnd.uniform(0.15, 0.85)
        p1 = min(max(p0 + rnd.gauss(0, 0.05), 0.01), 0.99)
        pt = min(max(p0 + rnd.gauss(0, 0.08), 0.01), 0.99)
        out.append(row(f"e{i}", f"c{i % clusters}", p0, p1, pt,
                       pre24=rnd.uniform(0, 0.2), pre72=rnd.uniform(0, 0.3),
                       nprior=math.log1p(rnd.randrange(30))))
    return out


# ---------------------------------------------------------------- the control

def test_control_does_not_beat_hold_on_noise():
    """A train-fitted control has no in-sample advantage, so on data with no
    structure it must land on hold rather than under it."""
    tr, te = noise(900, 150, 0), noise(900, 150, 1)
    ctl = poc.fit_control(tr, te)
    hold = st.mean(KL(r["p1"], poc.clip(r["p0"])) for r in te)
    got = st.mean(KL(r["p1"], ctl[r["eid"]]) for r in te)
    assert got / hold > 0.98


def test_control_recovers_a_planted_conditional_MEAN():
    """Least squares on the signed move fits a conditional MEAN, not a
    variance, so the relationship it can recover is a drift.

    Planted here: reversion toward 0.5 proportional to (p0 - 0.5), which is
    what the real control finds on both horizons. A variance-only
    relationship is NOT recoverable by this fit and there is a separate test
    pinning that, so the two are not confused again."""
    def make(seed):
        r2 = random.Random(seed)
        out = []
        for i in range(1600):
            p0 = r2.uniform(0.15, 0.85)
            drift = -0.25 * (p0 - 0.5)          # revert a quarter of the way
            p1 = min(max(p0 + drift + r2.gauss(0, 0.02), 0.01), 0.99)
            out.append(row(f"e{i}", f"c{i % 260}", p0, p1, p0))
        return out
    te = make(11)
    ctl = poc.fit_control(make(10), te)
    hold = st.mean(KL(r["p1"], poc.clip(r["p0"])) for r in te)
    got = st.mean(KL(r["p1"], ctl[r["eid"]]) for r in te)
    assert got < 0.5 * hold


def test_control_cannot_recover_a_variance_only_relationship():
    """The counterpart. Moves whose SPREAD depends on pre_move_24h but whose
    mean is zero carry nothing a least-squares fit on the signed move can
    use, so the control must land on hold.

    This exists because the first version of the module docstring claimed the
    control's edge was "volatility sizing". It is not, and cannot be."""
    def make(seed):
        r2 = random.Random(seed)
        out = []
        for i in range(1600):
            p0 = r2.uniform(0.25, 0.75)
            vol = r2.uniform(0.0, 0.3)
            p1 = min(max(p0 + r2.gauss(0, 0.02 + vol * 0.4), 0.01), 0.99)
            out.append(row(f"e{i}", f"c{i % 260}", p0, p1, p0, pre24=vol))
        return out
    te = make(11)
    ctl = poc.fit_control(make(10), te)
    hold = st.mean(KL(r["p1"], poc.clip(r["p0"])) for r in te)
    got = st.mean(KL(r["p1"], ctl[r["eid"]]) for r in te)
    assert got / hold > 0.98


def test_features_read_only_the_t0_keys():
    """post_move_* is the selection variable and a component of the target;
    n_follow_ups and burst_position are counted after t0. None may reach the
    control, or it is not a control.

    Asserted on the compiled constants, NOT on the source text: the first
    version of this test grepped the function's source and failed on the
    docstring that NAMES the excluded fields in order to explain why they are
    excluded. A text assertion over code is the wrong instrument -- it reads
    prose as behaviour."""
    keys = {c for c in poc.features.__code__.co_consts
            if isinstance(c, str) and c != poc.features.__doc__}
    assert keys <= {"p0", "pre24", "pre72", "nprior"}, keys
    # and it must actually use the ones it claims
    assert {"pre24", "pre72", "nprior"} <= keys


def test_normalise_reads_only_t0_fields_from_a_split_row():
    r = poc.normalise({"event_id": "e", "cluster_id": "c", "p_before": 0.4,
                       "p_after": 0.6, "pre_move_24h": 0.1,
                       "pre_move_72h": 0.2, "n_prior": 4,
                       "post_move_1h": 0.9, "n_follow_ups": 7,
                       "burst_position": "WITHIN", "move": 0.2})
    assert r["p0"] == 0.4 and r["p1"] == 0.6
    assert set(r) == {"eid", "cid", "p0", "p1", "pt", "pre24", "pre72",
                      "nprior"}


# -------------------------------------------------------------- the text fits

def test_fit_text_refuses_a_single_fold():
    with pytest.raises(ValueError, match="at least 2 folds"):
        poc.fit_text(noise(100, 20), None, n_folds=1)


def test_text_does_not_beat_the_control_on_noise():
    tr, te = noise(900, 150, 0), noise(900, 150, 1)
    ctl = poc.fit_control(tr, te)
    both = poc.fit_text(te, ctl)
    a = st.mean(KL(r["p1"], both[r["eid"]]) for r in te)
    b = st.mean(KL(r["p1"], ctl[r["eid"]]) for r in te)
    assert a / b > 0.98


def test_text_recovers_a_planted_overshoot_over_the_control():
    """p_text overshoots the realised move 2.5x; the combined fit should
    recover most of it and beat the control."""
    def make(seed):
        r2 = random.Random(seed)
        out = []
        for i in range(1400):
            p0 = r2.uniform(0.2, 0.8)
            d = r2.gauss(0, 0.04)
            p1 = min(max(p0 + d, 0.02), 0.98)
            pt = min(max(p0 + 2.5 * d, 0.01), 0.99)
            out.append(row(f"e{i}", f"c{i % 220}", p0, p1, pt))
        return out
    te = make(21)
    ctl = poc.fit_control(make(20), te)
    both = poc.fit_text(te, ctl)
    a = st.mean(KL(r["p1"], both[r["eid"]]) for r in te)
    b = st.mean(KL(r["p1"], ctl[r["eid"]]) for r in te)
    assert a < 0.6 * b


def test_shuffling_the_text_collapses_the_gain():
    """The placebo, as an assertion. Destroying the article->event pairing
    while keeping the marginal distribution of updates must remove the gain;
    if it does not, the gain was the extra free parameter."""
    def make(seed):
        r2 = random.Random(seed)
        out = []
        for i in range(1400):
            p0 = r2.uniform(0.2, 0.8)
            d = r2.gauss(0, 0.04)
            out.append(row(f"e{i}", f"c{i % 220}", p0,
                           min(max(p0 + d, 0.02), 0.98),
                           min(max(p0 + 2.5 * d, 0.01), 0.99)))
        return out
    te = make(21)
    ctl = poc.fit_control(make(20), te)
    real = st.mean(KL(r["p1"], poc.fit_text(te, ctl)[r["eid"]]) for r in te)
    # the UPDATE is shuffled, not p_text: see the note in the script. A
    # p_text shuffle leaves -p0 in the feature, which is not noise.
    upds = [r["pt"] - r["p0"] for r in te]
    random.Random(7).shuffle(upds)
    sh = [dict(r, pt=r["p0"] + u) for r, u in zip(te, upds)]
    fake = st.mean(KL(r["p1"], poc.fit_text(sh, ctl)[r["eid"]]) for r in sh)
    base = st.mean(KL(r["p1"], ctl[r["eid"]]) for r in te)
    assert real < base
    assert fake / base > 0.98


# ------------------------------------------------------------------- the folds

def test_folds_are_drawn_on_cluster_not_event():
    """Two events in one cluster must land in the SAME fold. This is the bug
    that inflated the published control from 0.974 to 0.944."""
    for cid in ("c1", "cluster-xyz", 42):
        f = poc.fold_of(cid)
        assert all(poc.fold_of(cid) == f for _ in range(5))
    a = [poc.fold_of(f"c{i}") for i in range(200)]
    assert set(a) == {0, 1}, "both folds must be reachable"


def test_fold_of_is_stable_across_processes():
    """crc32, not hash(): hash is salted per process, so folds would differ
    between runs and a replication would be a reshuffle."""
    import subprocess
    import sys as _s
    code = (
        "import importlib.util,pathlib;"
        f"s=importlib.util.spec_from_file_location('m', r'{ROOT}/scripts/"
        "price_only_control.py');m=importlib.util.module_from_spec(s);"
        "s.loader.exec_module(m);"
        "print([m.fold_of('c%d' % i) for i in range(12)])")
    outs = set()
    for _ in range(2):
        r = subprocess.run([_s.executable, "-c", code], capture_output=True,
                           text=True, env={"PYTHONHASHSEED": "random"})
        outs.add(r.stdout.strip())
    assert len(outs) == 1, f"fold assignment is not stable: {outs}"


def test_event_folds_would_leak_across_duplicated_clusters():
    """The concrete demonstration. Build clusters of near-identical rows; a
    fit cross-validated on EVENT id sees a near-duplicate of each scored row
    and scores better than the same fit folded on CLUSTER."""
    rnd = random.Random(5)
    rows = []
    for c in range(120):
        p0 = rnd.uniform(0.2, 0.8)
        d = rnd.gauss(0, 0.05)
        for k in range(8):                       # 8 near-copies per cluster
            rows.append(row(f"e{c}_{k}", f"c{c}",
                            p0 + rnd.gauss(0, 0.001),
                            min(max(p0 + d + rnd.gauss(0, 0.001), 0.02), .98),
                            min(max(p0 + 3 * d, 0.01), 0.99)))
    by_cluster = poc.fit_text(rows, None, 2)
    # the same readout, folded on EVENT -- what the published number did
    saved = poc.fold_of
    try:
        poc.fold_of = lambda cid, n=2: 0          # placeholder, replaced below
        import zlib
        def event_fold(rows_, n_folds=2):
            out = {}
            for f in range(n_folds):
                tr = [r for r in rows_
                      if zlib.crc32(r["eid"].encode()) % n_folds != f]
                te = [r for r in rows_
                      if zlib.crc32(r["eid"].encode()) % n_folds == f]
                w = poc.lstsq([poc.text_feature(r) for r in tr],
                              [r["p1"] - r["p0"] for r in tr])
                for r in te:
                    out[r["eid"]] = poc.clip(
                        r["p0"] + w[0] * (r["pt"] - r["p0"]))
            return out
        by_event = event_fold(rows)
    finally:
        poc.fold_of = saved
    a = st.mean(KL(r["p1"], by_event[r["eid"]]) for r in rows)
    b = st.mean(KL(r["p1"], by_cluster[r["eid"]]) for r in rows)
    assert a <= b, ("event folds must be no worse than cluster folds here -- "
                    "that is the leak this fold choice exists to close")


# --------------------------------------------------------------- the bootstrap

def test_cluster_bootstrap_straddles_zero_on_noise():
    te = noise(900, 150, 1)
    ctl = poc.fit_control(noise(900, 150, 0), te)
    both = poc.fit_text(te, ctl)
    lo, hi, ncl = poc.cluster_bootstrap(te, both, ctl, KL, draws=600)
    assert lo < 0 < hi
    assert ncl == 150


def test_cluster_bootstrap_is_wider_than_a_row_bootstrap():
    """The whole reason the published CI was wrong. With ~6 correlated rows
    per cluster, resampling rows understates the interval."""
    rnd = random.Random(11)
    rows = []
    for c in range(100):
        off = rnd.gauss(0, 0.05)
        for k in range(6):
            p0 = rnd.uniform(0.25, 0.75)
            rows.append(row(f"e{c}_{k}", f"c{c}", p0,
                            min(max(p0 + off, 0.02), 0.98), p0 + off * 2))
    ctl = {r["eid"]: poc.clip(r["p0"]) for r in rows}
    both = {r["eid"]: poc.clip(r["p0"] + 0.5 * (r["pt"] - r["p0"]))
            for r in rows}
    clo, chi, _ = poc.cluster_bootstrap(rows, both, ctl, KL, draws=1200)
    d = [KL(r["p1"], both[r["eid"]]) - KL(r["p1"], ctl[r["eid"]])
         for r in rows]
    rnd2 = random.Random(0)
    draws = sorted(st.mean(d[rnd2.randrange(len(d))] for _ in d)
                   for _ in range(1200))
    rlo, rhi = draws[30], draws[1169]
    assert (chi - clo) > (rhi - rlo)


def test_report_runs_end_to_end(tmp_path):
    rnd = random.Random(2)
    tr, te, preds = [], [], []
    for i in range(400):
        p0 = rnd.uniform(0.2, 0.8)
        d = rnd.gauss(0, 0.04)
        p1 = min(max(p0 + d, 0.02), 0.98)
        base = {"event_id": f"e{i}", "cluster_id": f"c{i % 60}",
                "p_before": p0, "p_after": p1, "pre_move_24h": 0.1,
                "pre_move_72h": 0.2, "n_prior": 3}
        (tr if i % 2 else te).append(base)
        if i % 2 == 0:
            preds.append({"event_id": f"e{i}", "p_before": p0, "p_after": p1,
                          "p_text": min(max(p0 + 2 * d, 0.01), 0.99)})
    for name, rows in (("train.jsonl", tr), ("test.jsonl", te)):
        (tmp_path / name).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "p.json").write_text(json.dumps({"rows": preds}))
    poc.report(tmp_path / "p.json", tmp_path / "test.jsonl",
               tmp_path / "train.jsonl", draws=200)


def test_a_p_text_shuffle_is_NOT_a_valid_placebo():
    """The bug this file now guards against.

    Shuffling p_text and keeping the usual `pt - p0` feature leaves -p0 in
    the feature, so the "random" regressor carries real information about
    the residual. Built on rows whose outcome depends on p0, a p_text
    shuffle beats the control while an update shuffle does not -- which is
    exactly the signature that appeared on real data and sent me looking for
    a fault in the result instead of in the placebo."""
    rnd = random.Random(17)
    rows_ = []
    for i in range(1500):
        p0 = rnd.uniform(0.15, 0.85)
        # outcome driven by p0 alone: reversion toward the centre
        p1 = min(max(p0 - 0.3 * (p0 - 0.5) + rnd.gauss(0, 0.02), .02), .98)
        rows_.append(row(f"e{i}", f"c{i % 240}", p0, p1,
                         min(max(p0 + rnd.gauss(0, 0.05), .01), .99)))
    # a DELIBERATELY powerless control, so any p0 information left in the
    # placebo's feature has somewhere to show up
    ctl = {r["eid"]: poc.clip(r["p0"]) for r in rows_}
    base = st.mean(KL(r["p1"], ctl[r["eid"]]) for r in rows_)

    pts = [r["pt"] for r in rows_]
    random.Random(3).shuffle(pts)
    bad = [dict(r, pt=p) for r, p in zip(rows_, pts)]
    bad_kl = st.mean(KL(r["p1"], poc.fit_text(bad, ctl)[r["eid"]])
                     for r in bad)

    upds = [r["pt"] - r["p0"] for r in rows_]
    random.Random(3).shuffle(upds)
    good = [dict(r, pt=r["p0"] + u) for r, u in zip(rows_, upds)]
    good_kl = st.mean(KL(r["p1"], poc.fit_text(good, ctl)[r["eid"]])
                      for r in good)

    assert bad_kl < base * 0.99, "the p_text shuffle should leak and win"
    assert good_kl > base * 0.99, "the update shuffle should not"
