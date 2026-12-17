"""Tests for scripts/build_judge_candidates.py."""
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "build_judge_candidates", ROOT / "scripts" / "build_judge_candidates.py")
bjc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bjc)


def ev(mid="m1", trig="2026-01-01T00:05:00Z", **kw):
    """An event whose trigger is NOT selected[0] -- the ordering that the
    retrieval score produces and that `trigger_entry` exists to see past."""
    base = {
        "event_id": f"c1@{trig}@6", "cluster_id": "c1", "market_id": mid,
        "question": f"Will {mid} happen?", "description": "criteria here",
        "trigger_ts": trig,
        "window_start": "2026-01-01T00:00:00Z",
        "window_end": "2026-01-01T06:00:00Z",
        "p_before": 0.4, "p_after": 0.7, "move": 0.3,
        "pre_move_24h": 0.01, "post_move_1h": 0.05,
        "selected": [
            {"ts": "2026-01-01T03:00:00Z", "headline": "BEST MATCH, LATER",
             "body": "b2"},
            {"ts": trig, "headline": "THE TRIGGER", "body": "b1"},
        ],
    }
    base.update(kw)
    return base


def test_it_uses_the_trigger_not_the_best_match():
    """The documented trap: `selected` is ordered by retrieval score, so its
    head is the best-MATCHING article, not the one the event is keyed on.
    Judging the wrong article would attach a verdict to a pair that never
    produced the event."""
    rows, _ = bjc.build([ev()])
    assert len(rows) == 1
    assert rows[0]["headline"] == "THE TRIGGER"
    assert rows[0]["ts"] == "2026-01-01T00:05:00Z"


def test_no_price_field_can_reach_the_judge():
    """The whole legality of this filter. A verdict formed with knowledge of
    the outcome would make every downstream number outcome-conditioned, and
    the events carry p_after right next to the fields we do want."""
    rows, _ = bjc.build([ev(), ev(mid="m2")])
    blob = json.dumps(rows)
    for k in bjc.FORBIDDEN:
        assert k not in blob, f"{k} leaked into the judge input"
    assert "0.7" not in blob and "0.4" not in blob


def test_one_row_per_ARTICLE_with_the_markets_collected():
    """A burst fans out across a cluster's markets. Grouping by article is
    what makes the judge's instruction prefix reusable and asks each question
    once instead of once per market."""
    rows, stats = bjc.build([ev(mid="m1"), ev(mid="m2"), ev(mid="m3")])
    assert len(rows) == 1, "same trigger article -> one prompt"
    assert {c["market_id"] for c in rows[0]["candidates"]} == {"m1", "m2", "m3"}
    assert stats["pairs"] == 3 and stats["articles"] == 1


def test_distinct_articles_stay_distinct():
    rows, _ = bjc.build([ev(trig="2026-01-01T00:05:00Z"),
                         ev(trig="2026-01-02T00:05:00Z")])
    assert len(rows) == 2
    assert len({r["article_id"] for r in rows}) == 2


def test_a_market_is_not_duplicated_within_an_article():
    """Two events on one market and one article -- overlapping windows do
    this -- must not ask the judge the same question twice."""
    rows, _ = bjc.build([ev(mid="m1"), ev(mid="m1", event_id="other")])
    assert len(rows[0]["candidates"]) == 1


def test_article_id_is_deterministic_and_matches_the_applier_key():
    """The two halves of a two-job pipeline rejoin on this id, with no
    sidecar file that could go stale between them."""
    a = bjc.article_id("2026-01-01T00:05:00Z", "THE TRIGGER")
    b = bjc.article_id("2026-01-01T00:05:00Z", "THE TRIGGER")
    assert a == b
    assert a != bjc.article_id("2026-01-01T00:05:00Z", "something else")
    assert a != bjc.article_id("2026-01-01T00:06:00Z", "THE TRIGGER")
    rows, _ = bjc.build([ev()])
    assert rows[0]["article_id"] == a


def test_an_event_with_no_trigger_article_is_counted_not_dropped_silently():
    rows, stats = bjc.build([ev(selected=[], trigger_ts=None)])
    assert rows == []
    assert stats["no trigger article"] == 1


def test_the_cap_limits_candidates_and_says_so():
    """One cluster has 456 events; an uncapped prompt for its article could
    not fit the context."""
    rows, stats = bjc.build([ev(mid=f"m{i}") for i in range(10)],
                            per_article_cap=4)
    assert len(rows[0]["candidates"]) == 4
    assert stats["articles capped"] == 1


def test_the_emitted_row_has_exactly_what_the_judge_prompt_reads():
    """build_prompt reads ts, headline, body and candidates[].market_id /
    question / description. Anything else is dead weight in the prompt, and
    anything missing is a KeyError inside a GPU job."""
    rows, _ = bjc.build([ev()])
    assert set(rows[0]) == {"article_id", "ts", "headline", "body",
                            "candidates"}
    assert set(rows[0]["candidates"][0]) == {"market_id", "question",
                                             "description"}


def test_main_refuses_to_overwrite(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(ev()) + "\n")
    out = tmp_path / "out.jsonl"
    out.write_text("keep me")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        bjc.main([str(src), "--out", str(out)])
    assert out.read_text() == "keep me"
