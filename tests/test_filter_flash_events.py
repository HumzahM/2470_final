"""The flash/first-take filter, which stands in for urgency==1 & take_seq==1.

`take_seq` does not exist in our wire. The first take is reconstructed from
the headline, so the reconstruction is what these tests pin.
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from filter_flash_events import (  # noqa: E402
    FLASH_URGENCY, LATER_TAKE, match_trigger, trigger_entry)


@pytest.mark.parametrize("headline", [
    "UPDATE 2-Parliament passes the bill",
    "UPDATE 1-Court rules against the government",
    "RPT-Central bank holds rates",
    "REFILE-Minister resigns after vote",
    "CORRECTED-Election result confirmed",
    "WRAPUP 3-Talks end without agreement",
    "FACTBOX-What happens next",
    "TIMELINE-How the crisis unfolded",
    "ANALYSIS-Why the vote matters",
    "INSTANT VIEW-Markets react to the decision",
])
def test_a_later_take_is_recognised(headline):
    assert LATER_TAKE.search(headline), f"{headline!r} should read as a later take"


@pytest.mark.parametrize("headline", [
    "Parliament passes the contested pension reform bill",
    "PARLIAMENT PASSES PENSION REFORM BILL",
    "Court rules against the government in landmark case",
    # A story merely ABOUT an update is not itself a later take.
    "Updated forecast shows slower growth next year",
    "Analysts expect the central bank to hold",
])
def test_a_first_take_is_not_flagged(headline):
    assert not LATER_TAKE.search(headline), \
        f"{headline!r} should read as a first take"


def test_the_flash_urgency_is_one():
    """Reuters sends the flash as urgency 1; the written story is 3."""
    assert FLASH_URGENCY == 1


class TestTriggerJoin:
    """The join is on the TIMESTAMP, because chain collapse may have taken
    the event's text from a fuller member while keeping the earliest ts --
    so the event's headline need not be a string in the index."""

    # Six content words minimum, because prefix subsumption refuses to act
    # on a shorter key -- two distinct short headlines can share their
    # opening words. "PARLIAMENT PASSES PENSION REFORM BILL" canonicalises
    # to five and is correctly NOT subsumed; that guard is MIN_PREFIX_WORDS.
    ALERT = "PARLIAMENT PASSES CONTESTED PENSION REFORM BILL TODAY"
    ROWS = [
        (ALERT, 1),
        ("Something entirely unrelated about shipping lanes", 3),
    ]

    def test_an_exact_canonical_match_joins(self):
        got = match_trigger(self.ALERT, self.ROWS)
        assert got is not None and got[1] == 1

    def test_case_and_punctuation_do_not_block_the_join(self):
        got = match_trigger(
            "Parliament passes contested pension reform bill today",
            self.ROWS)
        assert got is not None and got[1] == 1

    def test_a_fuller_event_headline_joins_by_prefix_subsumption(self):
        """The event may carry the written-through story's text while the
        index row at that instant is the truncated alert."""
        got = match_trigger(
            "Parliament passes contested pension reform bill today after a "
            "long and bitter debate",
            self.ROWS)
        assert got is not None and got[1] == 1

    def test_a_key_below_the_prefix_guard_does_not_subsume(self):
        """Five content words is not enough to claim two headlines are one."""
        rows = [("PARLIAMENT PASSES PENSION REFORM BILL", 1)]
        assert match_trigger(
            "Parliament passes pension reform bill after a long debate",
            rows) is None

    def test_an_unrelated_headline_does_not_join(self):
        assert match_trigger("Central bank holds rates steady today",
                             self.ROWS) is None

    def test_an_empty_headline_does_not_join(self):
        assert match_trigger("", self.ROWS) is None

    def test_no_rows_at_that_instant_is_not_a_match(self):
        assert match_trigger(self.ALERT, []) is None


class TestBuiltSets:
    """The sets this produced, if they are present."""

    @pytest.mark.parametrize("h", [24, 48, 72])
    def test_every_kept_event_is_a_flash_first_take(self, h):
        p = (pathlib.Path(__file__).resolve().parents[1]
             / "data" / "news_match" / f"events_flash_h{h}.jsonl")
        if not p.exists():
            pytest.skip(f"{p.name} not built here")
        rows = [json.loads(l) for l in p.open()]
        assert rows, "empty event set"
        bad = [r for r in rows
               if r.get("trigger_urgency") != 1
               or not r.get("trigger_first_take")]
        assert not bad, f"{len(bad)} events are not flash first-takes"

    @pytest.mark.parametrize("h", [24, 48, 72])
    def test_every_kept_event_is_first_of_its_burst(self, h):
        """A mid-burst trigger has already been priced; build_events drops
        them by default and the flash filter must not reintroduce any."""
        p = (pathlib.Path(__file__).resolve().parents[1]
             / "data" / "news_match" / f"events_flash_h{h}.jsonl")
        if not p.exists():
            pytest.skip(f"{p.name} not built here")
        rows = [json.loads(l) for l in p.open()]
        bad = [r for r in rows if r.get("burst_position") != "FIRST"]
        assert not bad, f"{len(bad)} events are mid-burst"


class TestTriggerEntry:
    """Which article's body the body gate measures."""

    def test_the_entry_at_the_trigger_timestamp_is_chosen(self):
        """`selected` is ordered by retrieval score, so its head is the
        best-MATCHING article, not the one the event is keyed on. Measuring
        the wrong entry's body would gate on the wrong article's text."""
        ev = {"trigger_ts": "T2", "selected": [
            {"ts": "T1", "body": "x" * 9000},
            {"ts": "T2", "body": ""},
        ]}
        assert trigger_entry(ev)["body"] == ""

    def test_evidence_is_used_when_selected_is_absent(self):
        ev = {"trigger_ts": "T1", "evidence": [{"ts": "T1", "body": "abc"}]}
        assert trigger_entry(ev)["body"] == "abc"

    def test_no_trigger_ts_falls_back_to_the_first_entry(self):
        ev = {"selected": [{"ts": "T7", "body": "abc"}]}
        assert trigger_entry(ev)["body"] == "abc"

    def test_an_unmatched_trigger_ts_falls_back_rather_than_failing(self):
        ev = {"trigger_ts": "NOPE", "selected": [{"ts": "T1", "body": "abc"}]}
        assert trigger_entry(ev)["body"] == "abc"

    def test_no_entries_at_all_is_an_empty_entry(self):
        assert trigger_entry({"trigger_ts": "T1"}) == {}


class TestBodyGatedSets:
    """The body-gated sets, which exist because urgency==1 selected the
    articles with NO text: 98.5% of flash triggers have an empty body, and
    the empty-body slice calls direction at chance (0.503 [0.463,0.543])
    while every slice with text excludes 0.5."""

    @pytest.mark.parametrize("name", ["text", "textall"])
    @pytest.mark.parametrize("h", [24, 72])
    def test_every_kept_event_clears_the_body_floor(self, name, h):
        p = (pathlib.Path(__file__).resolve().parents[1]
             / "data" / "news_match" / f"events_{name}_h{h}.jsonl")
        if not p.exists():
            pytest.skip(f"{p.name} not built here")
        rows = [json.loads(l) for l in p.open()]
        assert rows, "empty event set"
        bad = [r for r in rows if r.get("trigger_body_chars", 0) < 500]
        assert not bad, f"{len(bad)} events are under the 500-char floor"

    @pytest.mark.parametrize("h", [24, 72])
    def test_the_recorded_body_length_matches_the_trigger_article(self, h):
        """`trigger_body_chars` is what the gate decided on, so it has to be
        the length of the trigger entry's body and not of some other
        member of the chain."""
        p = (pathlib.Path(__file__).resolve().parents[1]
             / "data" / "news_match" / f"events_textall_h{h}.jsonl")
        if not p.exists():
            pytest.skip(f"{p.name} not built here")
        for row in [json.loads(l) for l in p.open()][:200]:
            body = (trigger_entry(row).get("body") or "").strip()
            assert row["trigger_body_chars"] == len(body)

    @pytest.mark.parametrize("h", [24, 72])
    def test_the_first_take_variant_is_a_subset_of_the_later_take_one(self, h):
        """`textall` keeps UPDATE/RPT triggers and `text` does not, so the
        strict set can only be smaller. If it is not, the two were built
        from different pools and are not comparable."""
        base = pathlib.Path(__file__).resolve().parents[1] / "data" / "news_match"
        strict, loose = base / f"events_text_h{h}.jsonl", base / f"events_textall_h{h}.jsonl"
        if not (strict.exists() and loose.exists()):
            pytest.skip("body-gated sets not built here")
        ids = {json.loads(l)["event_id"] for l in loose.open()}
        missing = [json.loads(l)["event_id"] for l in strict.open()
                   if json.loads(l)["event_id"] not in ids]
        assert not missing, f"{len(missing)} strict events absent from textall"
