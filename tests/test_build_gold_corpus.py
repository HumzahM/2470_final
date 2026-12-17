"""Tests for scripts/build_gold_corpus.py."""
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


bgc = _load("build_gold_corpus", "scripts/build_gold_corpus.py")
bjc = _load("build_judge_candidates", "scripts/build_judge_candidates.py")


def ev(mid="m1", q="Will the shutdown end?", p0=0.10, p1=0.97,
       pre=0.01, cl="c1", trig="2026-01-01T00:05:00Z"):
    return {"event_id": f"{cl}@{trig}@{mid}", "cluster_id": cl,
            "market_id": mid, "question": q, "description": "d",
            "category": "other", "trigger_ts": trig,
            "p_before": p0, "p_after": p1, "pre_move_24h": pre,
            "selected": [{"ts": trig, "headline": "TRUMP SIGNS BILL",
                          "body": "body text"}]}


def verdicts(e, relation="SETTLES", direction="UP", magnitude="LARGE"):
    k, _ = bgc.key_of(e)
    return {k: {"market_id": e["market_id"], "relation": relation,
                "direction": direction, "magnitude": magnitude,
                "reason": "settles it"}}


def test_a_single_judge_is_not_enough_when_two_are_required():
    """Consensus is the whole precision mechanism: neither judge is reliable
    (65% and 63% against sonnet, 56% with each other on direction)."""
    e = ev()
    a, b = verdicts(e), verdicts(e, relation="SHIFTS")
    kept, st = bgc.select([e], [a, b])
    assert kept == []
    assert st["x no consensus on relation"] == 1
    kept, _ = bgc.select([e], [a, verdicts(e)])
    assert len(kept) == 1


def test_an_event_missing_from_one_judge_is_not_quietly_kept():
    e = ev()
    kept, st = bgc.select([e], [verdicts(e), {}])
    assert kept == [] and st["x not judged by all"] == 1


@pytest.mark.parametrize("q", [
    "Will Lee Jae-myung win by between 5-8%?",
    "Will Tisza win the national list vote by 12-15%?",
    "Will the Labor Party win by 40 or more seats?",
    "Will Rafal Trzaskowski win by 0-4%?",
    "Will 20 ships transit the Strait of Hormuz on any day in March?",
    "Will there be 30 or more average daily transits of the Strait?",
])
def test_precision_questions_are_excluded(q):
    """These move the WRONG way on news that is unambiguously good for the
    subject -- the exit poll showing a 12.4% margin took "win by 5-8%" from
    0.025 to 0.942. They test precision, not direction."""
    e = ev(q=q)
    kept, _ = bgc.select([e], [verdicts(e), verdicts(e)])
    assert kept == [], q


def test_an_ordinary_question_is_not_caught_by_those_patterns():
    for q in ("Will the government shutdown end November 13?",
              "Will Netflix (NFLX) beat quarterly earnings?",
              "Will Max Verstappen win the 2025 F1 British Grand Prix Pole?"):
        e = ev(q=q)
        kept, _ = bgc.select([e], [verdicts(e), verdicts(e)])
        assert len(kept) == 1, q


def test_a_pre_moved_event_is_excluded():
    """A large pre-move means the market already had the story and the
    article is a restatement, so the direction was not learned from it."""
    e = ev(pre=0.40)
    kept, st = bgc.select([e], [verdicts(e), verdicts(e)])
    assert kept == [] and st["x pre-moved or unmeasured"] == 1


def test_an_unmeasured_pre_move_is_not_treated_as_fresh():
    e = ev(pre=None)
    kept, _ = bgc.select([e], [verdicts(e), verdicts(e)])
    assert kept == []


def test_the_outcome_conditioned_filters_are_the_ones_documented():
    """min_move and resolved_endpoint read p_after. The test exists so that
    nobody later removes the star from the docstring while these remain."""
    small = ev(p0=0.50, p1=0.55)
    kept, st = bgc.select([small], [verdicts(small), verdicts(small)],
                          min_move=0.10)
    assert kept == [] and st["x move below threshold"] == 1
    mid = ev(p0=0.20, p1=0.55)
    kept, st = bgc.select([mid], [verdicts(mid), verdicts(mid)],
                          min_move=0.10, resolved=True)
    assert kept == [] and st["x endpoint not resolved"] == 1
    kept, _ = bgc.select([mid], [verdicts(mid), verdicts(mid)],
                         min_move=0.10, resolved=False)
    assert len(kept) == 1


def test_the_cluster_quota_stops_one_market_dominating():
    """3 Hormuz clusters were 24% of the rows of the last cut. A corpus of
    N events from N/2 clusters is not N independent examples."""
    evs = [ev(mid=f"m{i}", trig=f"2026-01-0{i+1}T00:05:00Z") for i in range(6)]
    js = {}
    for e in evs:
        js.update(verdicts(e))
    kept, st = bgc.select(evs, [js, js], per_cluster=2)
    assert len(kept) == 2
    assert st["x cluster quota"] == 4


def test_it_keeps_the_biggest_moves_when_the_quota_bites():
    evs = [ev(mid="m1", p1=0.93, trig="2026-01-01T00:05:00Z"),
           ev(mid="m2", p1=0.99, trig="2026-01-02T00:05:00Z")]
    js = {}
    for e in evs:
        js.update(verdicts(e))
    kept, _ = bgc.select(evs, [js, js], per_cluster=1)
    assert kept[0][0]["market_id"] == "m2", "0.99 is the larger move from 0.10"


def test_the_join_is_on_the_trigger(monkeypatch):
    """Same contract as the applier: a verdict keyed on the best-MATCHING
    article must not be attached to the event."""
    e = ev()
    e["selected"].insert(0, {"ts": "2026-01-01T03:00:00Z",
                             "headline": "BEST MATCH", "body": ""})
    wrong = (bjc.article_id("2026-01-01T03:00:00Z", "BEST MATCH"), "m1")
    kept, st = bgc.select([e], [{wrong: {"relation": "SETTLES"}},
                                {wrong: {"relation": "SETTLES"}}])
    assert kept == [] and st["x not judged by all"] == 1


def test_the_harness_split_is_preserved_not_reinvented(tmp_path):
    """A self-invented split is not held out. The gold_split field has to come
    from which FILE the event was read from."""
    e1, e2 = ev(mid="m1"), ev(mid="m2", cl="c2",
                              trig="2026-02-02T00:05:00Z")
    te = tmp_path / "split_x_test.jsonl"
    tr = tmp_path / "split_x_train.jsonl"
    te.write_text(json.dumps(e1) + "\n")
    tr.write_text(json.dumps(e2) + "\n")
    js = tmp_path / "v.jsonl"
    rows = {}
    for e in (e1, e2):
        k, _ = bgc.key_of(e)
        rows.setdefault(k[0], []).append(
            {"market_id": e["market_id"], "relation": "SETTLES",
             "direction": "UP", "magnitude": "LARGE", "reason": "r"})
    js.write_text("".join(json.dumps({"article_id": a, "verdicts": v}) + "\n"
                          for a, v in rows.items()))
    out = tmp_path / "gold.jsonl"
    bgc.main(["--splits", str(te), str(tr), "--verdicts", str(js), str(js),
              "--out", str(out)])
    got = {json.loads(l)["market_id"]: json.loads(l)["gold_split"]
           for l in out.read_text().splitlines()}
    assert got == {"m1": "test", "m2": "train"}


def test_main_refuses_to_overwrite(tmp_path):
    src = tmp_path / "split_x_test.jsonl"
    src.write_text(json.dumps(ev()) + "\n")
    js = tmp_path / "v.jsonl"
    js.write_text("")
    out = tmp_path / "gold.jsonl"
    out.write_text("keep")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        bgc.main(["--splits", str(src), "--verdicts", str(js), "--out", str(out)])
    assert out.read_text() == "keep"


# ------------------------------------------- the t0-only consensus criteria

def test_direction_consensus_requires_the_judges_to_AGREE_not_to_be_right():
    """The distinction the star depends on. Agreement between judges is
    observable at t0; agreement with the realised move is not."""
    e = ev()
    up, down = verdicts(e, direction="UP"), verdicts(e, direction="DOWN")
    kept, st = bgc.select([e], [up, down], direction_consensus=True)
    assert kept == [] and st["x no consensus on direction"] == 1
    kept, _ = bgc.select([e], [up, verdicts(e, direction="UP")],
                         direction_consensus=True)
    assert len(kept) == 1


def test_direction_consensus_on_NONE_is_not_a_consensus():
    """Two judges both declining to pick a side is agreement that the event is
    indeterminate -- the opposite of what this corpus wants."""
    e = ev()
    none = verdicts(e, direction="NONE")
    kept, st = bgc.select([e], [none, none], direction_consensus=True)
    assert kept == [] and st["x no consensus on direction"] == 1


def test_a_wrong_but_agreed_direction_is_still_KEPT():
    """Deliberate. Filtering on whether the judges matched p_after would make
    the corpus outcome-conditioned in its DIRECTION claim too, and it is what
    kept 'Brown University shooter arrested?' (0.805 -> 0.027 on SUSPECT
    IDENTIFIED) in an earlier cut: right label, confused reasoning."""
    e = ev(p0=0.10, p1=0.97)                    # realised move is UP
    down = verdicts(e, direction="DOWN")        # both judges say DOWN
    kept, _ = bgc.select([e], [down, down], direction_consensus=True)
    assert len(kept) == 1


def test_want_magnitude_also_needs_consensus():
    e = ev()
    lg, mod = verdicts(e, magnitude="LARGE"), verdicts(e, magnitude="MODERATE")
    kept, st = bgc.select([e], [lg, mod], want_magnitude=["LARGE"])
    assert kept == [] and st["x no consensus on magnitude"] == 1
    kept, _ = bgc.select([e], [lg, verdicts(e, magnitude="LARGE")],
                         want_magnitude=["LARGE"])
    assert len(kept) == 1


def test_SHIFTS_can_be_admitted_so_the_netflix_case_survives():
    """"UPDATE 1-Netflix misses earnings targets" against "Will Netflix beat
    quarterly earnings?" is SHIFTS, not SETTLES, and its direction could not
    be plainer. SETTLES-only left 59 events from 72,285."""
    e = ev(q="Will Netflix (NFLX) beat quarterly earnings?", p0=0.785, p1=0.015)
    v = verdicts(e, relation="SHIFTS", direction="DOWN")
    kept, _ = bgc.select([e], [v, v], want=("SETTLES",))
    assert kept == []
    kept, _ = bgc.select([e], [v, v], want=("SETTLES", "SHIFTS"),
                         direction_consensus=True)
    assert len(kept) == 1


def test_require_judges_right_removes_the_anti_intuitive_rows():
    """The Fidesz case: both judges read "HIGH TURNOUT IS RESULT OF FIDESZ
    MOBILISATION" as good for Fidesz, and the market took "win at least 70
    seats?" from 0.695 to 0.006. Direction consensus cannot see this because
    the judges agree with each other; only the outcome exposes it."""
    e = ev(q="Will Fidesz-KDNP win 70 seats?", p0=0.695, p1=0.006)
    up = verdicts(e, relation="SHIFTS", direction="UP")
    kept, _ = bgc.select([e], [up, up], want=("SETTLES", "SHIFTS"),
                         direction_consensus=True)
    assert len(kept) == 1, "consensus alone keeps it"
    kept, st = bgc.select([e], [up, up], want=("SETTLES", "SHIFTS"),
                          direction_consensus=True, judges_right=True)
    assert kept == [] and st["x judges read it the other way"] == 1


def test_require_judges_right_splits_a_date_ladder():
    """One article, two markets differing only in the date: "end November 12?"
    went 0.675 -> 0.005 while "end November 13?" went 0.310 -> 0.926. The
    reader-obvious one survives and the precision trap does not."""
    trig = "2026-11-12T00:05:00Z"
    e12 = ev(mid="m12", q="Will the government shutdown end November 12?",
             p0=0.675, p1=0.005, trig=trig)
    e13 = ev(mid="m13", q="Will the government shutdown end November 13?",
             p0=0.310, p1=0.926, trig=trig, cl="c2")
    js = {}
    for e in (e12, e13):
        js.update(verdicts(e, relation="SHIFTS", direction="UP"))
    kept, _ = bgc.select([e12, e13], [js, js], want=("SETTLES", "SHIFTS"),
                         direction_consensus=True, judges_right=True)
    assert [e["market_id"] for e, _, _ in kept] == ["m13"]


def test_judges_right_still_needs_them_to_agree_with_each_other():
    e = ev(p0=0.10, p1=0.97)
    kept, st = bgc.select([e], [verdicts(e, direction="UP"),
                                verdicts(e, direction="DOWN")],
                          judges_right=True)
    assert kept == [] and st["x judges read it the other way"] == 1


# ---------------------------------------------------------------- curation

def test_an_excluded_event_is_dropped_and_counted():
    """The last 30% of precision was unreachable automatically -- the
    entity-overlap filter ran at 63-67% against a 68% base rate -- so the
    hand-curation path has to be as testable as the regexes."""
    keep, drop = ev(cl="c1"), ev(cl="c2", mid="m2")
    js = [{**verdicts(keep), **verdicts(drop)}] * 2
    kept, st = bgc.select([keep, drop], js, per_cluster=2,
                          exclude={drop["event_id"]:
                                   {"reason": "weak-inference"}})
    assert [e["event_id"] for e, _, _ in kept] == [keep["event_id"]]
    assert st["x hand-curated out"] == 1
    assert st["  - weak-inference"] == 1


def test_curation_runs_after_the_cluster_quota_not_before():
    """If the exclusion were applied first, dropping one row of a cluster
    would promote a row the quota had rejected -- changing the corpus in a
    way the reader never signed off on. The quota is computed on the rows
    that were reviewed."""
    big = ev(cl="c1", mid="m1", p0=0.10, p1=0.99)     # |mv| 0.89, reviewed
    mid = ev(cl="c1", mid="m2", p0=0.10, p1=0.95)     # |mv| 0.85, reviewed
    small = ev(cl="c1", mid="m3", p0=0.10, p1=0.93)   # |mv| 0.83, over quota
    js = [{**verdicts(big), **verdicts(mid), **verdicts(small)}] * 2
    kept, _ = bgc.select([big, mid, small], js, per_cluster=2,
                         exclude={big["event_id"]: {"reason": "not-derivable"}})
    # `small` is NOT promoted into the freed slot.
    assert [e["market_id"] for e, _, _ in kept] == ["m2"]


def test_an_unknown_event_id_in_the_curation_file_is_harmless():
    """Curation files outlive the filters they were written against; a drop
    for a row some later filter already removed must not be an error."""
    e = ev()
    kept, st = bgc.select([e], [verdicts(e)] * 2,
                          exclude={"nope@2026-01-01T00:00:00Z@m9":
                                   {"reason": "weak-inference"}})
    assert len(kept) == 1 and st["x hand-curated out"] == 0
    assert not [k for k in st if k.startswith("  - ")]  # and nothing tallied


def test_a_drop_with_no_reason_is_refused(tmp_path):
    """An unexplained exclusion is indistinguishable from p-hacking."""
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"c1@t@m1": {"note": "felt wrong"}}))
    with pytest.raises(SystemExit, match="no reason"):
        bgc.load_curation(f)


def test_a_curation_file_that_is_a_list_is_refused(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps([{"event_id": "c1@t@m1", "reason": "x"}]))
    with pytest.raises(SystemExit, match="keyed by event_id"):
        bgc.load_curation(f)


def test_the_review_file_carries_every_drop_so_it_can_be_overturned(tmp_path):
    keep, drop = ev(cl="c1"), ev(cl="c2", mid="m2", q="Will Austria win?")
    js = tmp_path / "v.jsonl"
    k_keep, _ = bgc.key_of(keep)
    k_drop, _ = bgc.key_of(drop)
    with open(js, "w") as fh:
        for e, k in ((keep, k_keep), (drop, k_drop)):
            fh.write(json.dumps({"article_id": k[0], "verdicts": [
                {"market_id": e["market_id"], "relation": "SETTLES",
                 "direction": "UP", "magnitude": "LARGE", "reason": "r"}]})
                     + "\n")
    sp = tmp_path / "split_test.jsonl"
    sp.write_text("".join(json.dumps(e) + "\n" for e in (keep, drop)))
    cur = tmp_path / "c.json"
    cur.write_text(json.dumps({drop["event_id"]: {
        "row": 1, "reason": "subject-not-named",
        "note": "the article never names Austria",
        "question": drop["question"], "headline": "SOMEONE WINS"}}))
    rv = tmp_path / "review.md"
    assert bgc.main(["--splits", str(sp), "--verdicts", str(js), str(js),
                     "--out", str(tmp_path / "g.jsonl"), "--review", str(rv),
                     "--exclude", str(cur), "--min-move", "0.10"]) == 0
    md = rv.read_text()
    assert "## Dropped by hand — 1" in md
    assert "subject-not-named" in md
    assert "the article never names Austria" in md
    assert "Will Austria win?" in md
    # and the kept row is still the kept row
    assert json.loads((tmp_path / "g.jsonl").read_text().strip()
                      )["event_id"] == keep["event_id"]


# ------------------------------------------------- resolved-endpoint removal

def test_drop_resolved_removes_both_boundaries():
    """A settled market stops asking how far the news moves the price."""
    up = ev(cl="c1", mid="m1", p0=0.10, p1=0.998)
    dn = ev(cl="c2", mid="m2", p0=0.90, p1=0.002)
    mid = ev(cl="c3", mid="m3", p0=0.30, p1=0.60)
    js = [{**verdicts(up), **verdicts(dn, direction="DOWN"),
           **verdicts(mid)}] * 2
    kept, st = bgc.select([up, dn, mid], js, resolved=False,
                          drop_resolved=0.005)
    assert [e["market_id"] for e, _, _ in kept] == ["m3"]
    assert st["x resolved (p_after outside 0.005..0.995)"] == 2


def test_drop_resolved_keeps_a_row_just_inside_the_band():
    e = ev(p0=0.10, p1=0.99)                       # 0.99 < 0.995, so it stays
    kept, _ = bgc.select([e], [verdicts(e)] * 2, resolved=False,
                         drop_resolved=0.005)
    assert len(kept) == 1


def test_drop_resolved_runs_after_the_quota_not_before():
    """Same hazard as curation: dropping a resolved row must not promote the
    row the quota rejected, because that row was never read."""
    a = ev(cl="c1", mid="m1", p0=0.02, p1=0.999)   # |mv| .979, resolves
    b = ev(cl="c1", mid="m2", p0=0.05, p1=0.95)    # |mv| .90,  survives
    c = ev(cl="c1", mid="m3", p0=0.10, p1=0.90)    # |mv| .80,  over quota
    js = [{**verdicts(a), **verdicts(b), **verdicts(c)}] * 2
    kept, _ = bgc.select([a, b, c], js, resolved=False, per_cluster=2,
                         drop_resolved=0.005)
    assert [e["market_id"] for e, _, _ in kept] == ["m2"]


def test_drop_resolved_is_off_by_default():
    e = ev(p0=0.10, p1=1.0)
    kept, _ = bgc.select([e], [verdicts(e)] * 2, resolved=False)
    assert len(kept) == 1
