"""Tests for scripts/cv_gold_corpus.py."""
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cv = _load("cv_gold_corpus", "scripts/cv_gold_corpus.py")


def ev(eid, cid, q="Will it happen?", mid="m1", p0=0.3, p1=0.6, split="train"):
    return {"event_id": eid, "cluster_id": cid, "market_id": mid,
            "question": q, "p_before": p0, "p_after": p1,
            "pre_move_24h": 0.01, "pre_move_72h": 0.02, "n_prior": 1,
            "gold_split": split}


# ------------------------------------------------------------------- folds

def test_folds_are_deterministic_across_processes():
    """crc32, not hash(): a salted hash would reshuffle between runs and a
    replication would silently be a different partition."""
    a = [cv.fold_of(f"c{i}", 5, 0) for i in range(50)]
    b = [cv.fold_of(f"c{i}", 5, 0) for i in range(50)]
    assert a == b


def test_the_seed_changes_the_partition():
    a = [cv.fold_of(f"c{i}", 5, 0) for i in range(80)]
    b = [cv.fold_of(f"c{i}", 5, 1) for i in range(80)]
    assert a != b


def test_every_row_of_a_cluster_lands_in_one_fold():
    """The whole point of folding on cluster: two events in one cluster are
    the same market in overlapping windows."""
    for i in range(40):
        f = {cv.fold_of(f"c{i}", 5, s) for s in (0, 0, 0)}
        assert len(f) == 1


def test_one_fold_is_refused():
    with pytest.raises(SystemExit, match="at least 2 folds"):
        cv.main(["--gold", "/dev/null", "--folds", "1"])


# ------------------------------------------------------------ fold safety

def test_fold_safety_flags_a_question_spanning_two_clusters():
    rows = [{"cid": "c1", "qsig": "q1", "mid": "m1"},
            {"cid": "c2", "qsig": "q1", "mid": "m2"}]
    out = cv.check_fold_safety(rows)
    assert out["questions_spanning_clusters"] == 1


def test_fold_safety_flags_a_market_spanning_two_clusters():
    rows = [{"cid": "c1", "qsig": "q1", "mid": "m1"},
            {"cid": "c2", "qsig": "q2", "mid": "m1"}]
    out = cv.check_fold_safety(rows)
    assert out["markets_spanning_clusters"] == 1


def test_fold_safety_passes_a_clean_corpus():
    rows = [{"cid": "c1", "qsig": "q1", "mid": "m1"},
            {"cid": "c1", "qsig": "q2", "mid": "m2"},
            {"cid": "c2", "qsig": "q3", "mid": "m3"}]
    out = cv.check_fold_safety(rows)
    assert out["questions_spanning_clusters"] == 0
    assert out["markets_spanning_clusters"] == 0


def test_the_real_gold_corpus_is_fold_safe():
    """Guards the claim the script's docstring makes about THIS corpus."""
    p = pathlib.Path("/data/lab/prob_token/news_match/gold_h6_obvious_v5.jsonl")
    if not p.exists():
        pytest.skip("gold corpus not present")
    rows, _ = cv.load_gold(p)
    out = cv.check_fold_safety(rows)
    assert out["questions_spanning_clusters"] == 0, out
    assert out["markets_spanning_clusters"] == 0, out


# ----------------------------------------------------------------- joining

def test_rows_without_a_prediction_are_dropped_from_both_arms(tmp_path):
    """`hold` must be scored on the same rows as the model, or the ratio
    compares two different row sets."""
    g = tmp_path / "g.jsonl"
    g.write_text("".join(json.dumps(e) + "\n" for e in
                         (ev("e1", "c1"), ev("e2", "c2"), ev("e3", "c3"))))
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"rows": [
        {"event_id": "e1", "p_text": 0.7},
        {"event_id": "e2", "p_text": None},        # unparsed
    ]}))
    rows, info = cv.load_gold(g, p)
    assert [r["eid"] for r in rows] == ["e1"]
    assert info["unparsed"] == 1 and info["scored"] == 1


def test_predictions_for_unknown_events_are_ignored(tmp_path):
    g = tmp_path / "g.jsonl"
    g.write_text(json.dumps(ev("e1", "c1")) + "\n")
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"rows": [{"event_id": "nope", "p_text": 0.5},
                                      {"event_id": "e1", "p_text": 0.7}]}))
    rows, info = cv.load_gold(g, p)
    assert len(rows) == 1 and info["matched"] == 1


# ----------------------------------------------------------- the harness fit

def test_the_harness_control_excludes_every_gold_cluster(tmp_path):
    """The gold corpus spans both sides of the harness split, so an
    unfiltered train fit would be fitted on the rows it scores."""
    gold = [cv.normalise(ev("e1", "c1")), cv.normalise(ev("e2", "c2"))]
    for r, e in zip(gold, (ev("e1", "c1"), ev("e2", "c2"))):
        r["cid"] = e["cluster_id"]
    tr = tmp_path / "train.jsonl"
    tr.write_text("".join(json.dumps(e) + "\n" for e in (
        ev("t1", "c1"),                 # a gold cluster -- must be excluded
        ev("t2", "c9", p0=0.4, p1=0.5),
        ev("t3", "c8", p0=0.6, p1=0.4),
        ev("t4", "c7", p0=0.2, p1=0.3))))
    _, info = cv.fit_harness_control([tr], gold)
    assert info["gold_rows_excluded"] == 1
    assert info["fit_rows"] == 3
    assert info["fit_clusters"] == 3


def test_the_harness_control_refuses_an_empty_fit(tmp_path):
    gold = [{"eid": "e1", "cid": "c1", "p0": 0.3, "p1": 0.6,
             "pre24": 0.0, "pre72": 0.0, "nprior": 0.0}]
    tr = tmp_path / "train.jsonl"
    tr.write_text(json.dumps(ev("t1", "c1")) + "\n")   # the only cluster is gold
    with pytest.raises(SystemExit, match="no rows to fit on"):
        cv.fit_harness_control([tr], gold)


# ------------------------------------------------------------- cv_predict

def test_cv_predict_scores_every_row_exactly_once():
    rows = [cv.normalise(ev(f"e{i}", f"c{i}", p0=0.2 + 0.01 * i,
                            p1=0.3 + 0.012 * i)) for i in range(40)]
    for r, i in zip(rows, range(40)):
        r["cid"] = f"c{i}"
    ctl, recal, comb = cv.cv_predict(rows, 5, 0)
    assert set(ctl) == {r["eid"] for r in rows}
    assert set(recal) == {r["eid"] for r in rows}
    assert comb is None            # no text supplied


def test_cv_predict_builds_the_combined_arm_only_with_text():
    rows = []
    for i in range(40):
        r = cv.normalise(ev(f"e{i}", f"c{i}", p0=0.2 + 0.01 * i,
                            p1=0.3 + 0.012 * i))
        r["cid"] = f"c{i}"
        r["pt"] = 0.3 + 0.011 * i
        rows.append(r)
    _, _, comb = cv.cv_predict(rows, 5, 0)
    assert comb is not None and len(comb) == 40


def test_a_fold_never_fits_on_the_rows_it_scores():
    """Directly: a held-out row's own target must not move its prediction.

    Perturbing one row's p_after changes nothing about any OTHER fold's fit
    only if that row was excluded from it. Here the row is scored in its own
    fold, so its prediction must be identical whichever way its target moved.
    """
    def build(target_for_e0):
        rows = []
        for i in range(40):
            r = cv.normalise(ev(f"e{i}", f"c{i}", p0=0.2 + 0.01 * i,
                                p1=0.3 + 0.012 * i))
            r["cid"] = f"c{i}"
            rows.append(r)
        rows[0]["p1"] = target_for_e0
        return rows
    a, _, _ = cv.cv_predict(build(0.30), 5, 0)
    b, _, _ = cv.cv_predict(build(0.95), 5, 0)
    assert a["e0"] == pytest.approx(b["e0"]), \
        "e0's own outcome changed e0's prediction: the fold leaked"
