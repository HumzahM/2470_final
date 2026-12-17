"""Retrieval stage for the market belief-update experiment.

What is tested is the part that decides what EVIDENCE an example contains.
Two failure modes matter more than recall here, and neither is loud:

  - including news published at or before t, which is already priced into the
    prior the model is handed, so the "evidence" explains a move the model
    was told about;
  - keeping events whose evidence does not bear on them, which teaches that
    prices jump for no reason.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from match_news import (content_words, dedup_candidates,  # noqa: E402
                        score_headline, shortlist)


class Row:
    """Stands in for a parquet row; itertuples gives attribute access."""
    def __init__(self, ts, headline, body=""):
        self.ts, self.headline, self.body = ts, headline, body


class Frame:
    def __init__(self, rows): self._rows = rows
    def itertuples(self, index=False): return iter(self._rows)


EVENT = {
    "question": "Will MicroStrategy sell any Bitcoin by May 31, 2026?",
    "description": "Resolves YES if MicroStrategy discloses a sale of bitcoin.",
    "window_start": "2026-05-07T00:00:00Z",
    "window_end": "2026-05-10T00:00:00Z",
}


def test_stop_words_do_not_drive_the_match():
    w = content_words("Will the price of Bitcoin be above $100,000?")
    assert "bitcoin" in w and "price" in w
    for junk in ("will", "the", "of", "be"):
        assert junk not in w, f"{junk!r} would match every headline ever written"


def test_a_relevant_headline_outranks_an_irrelevant_one():
    w = content_words(EVENT["question"])
    rel = score_headline(w, "MicroStrategy sells 2,000 bitcoin, filing shows")
    irr = score_headline(w, "Brazil soybean exports rise in April")
    assert rel > irr and irr == 0.0


def test_the_headline_counts_for_more_than_the_body():
    w = content_words(EVENT["question"])
    in_head = score_headline(w, "MicroStrategy bitcoin sale", "")
    in_body = score_headline(w, "Company files update", "MicroStrategy bitcoin sale")
    assert in_head > in_body, "a headline match must outweigh a body mention"


def test_news_at_or_before_t0_is_excluded():
    """It is already in the prior, so including it leaks the move's cause.

    The window is half-open (t0, t1]. A story stamped exactly t0 is part of
    what produced the price the model is given.
    """
    rows = [Row("2026-05-07T00:00:00Z", "MicroStrategy bitcoin sale rumour"),
            Row("2026-05-06T12:00:00Z", "MicroStrategy bitcoin plans"),
            Row("2026-05-08T09:00:00Z", "MicroStrategy sells bitcoin, filing shows")]
    got = shortlist(EVENT, [Frame(rows)], top_k=10, min_score=0.0)
    stamps = {g["ts"] for g in got}
    assert "2026-05-08T09:00:00Z" in stamps
    assert "2026-05-07T00:00:00Z" not in stamps, "news AT t0 is already priced in"
    assert "2026-05-06T12:00:00Z" not in stamps, "news before t0 is already priced in"


def test_news_after_the_window_is_excluded():
    """Evidence after t+h would be hindsight about the price being predicted."""
    rows = [Row("2026-05-11T09:00:00Z", "MicroStrategy sells bitcoin, filing shows")]
    assert shortlist(EVENT, [Frame(rows)], top_k=10, min_score=0.0) == []


def test_an_event_with_no_relevant_news_yields_nothing_to_drop_it_on():
    rows = [Row("2026-05-08T09:00:00Z", "Brazil soybean exports rise in April"),
            Row("2026-05-09T09:00:00Z", "Norway cuts policy rate")]
    assert shortlist(EVENT, [Frame(rows)], top_k=10, min_score=0.12) == []


def test_candidates_come_back_ranked_and_capped():
    # Headlines must be DISTINCT to fill the cap. This test used to repeat
    # two headlines five times each and assert the cap returned 3, which
    # asserted the very bug dedup fixes: republished stories eating slots.
    rows = [Row(f"2026-05-08T{h:02d}:00:00Z",
                f"MicroStrategy bitcoin sale tranche {h} reported")
            for h in range(10)]
    got = shortlist(EVENT, [Frame(rows)], top_k=3, min_score=0.0)
    assert len(got) == 3
    assert [g["score"] for g in got] == sorted((g["score"] for g in got), reverse=True)


def test_distinctive_words_outweigh_common_ones():
    """The bug that made the first dataset worthless, pinned as a property.

    Scoring every matched word equally, "MicroStrategy sells any Bitcoin by
    May 31, 2026?" returned "LIVE MARKETS-Thursday is Friday's warm-up act"
    and "NATGAS PIPELINE CRITICAL NOTICE" as top matches -- scored on
    `market`, `data`, `update`. All 368 events hit the shortlist cap and none
    was dropped, which is what a matcher that matches everything looks like
    from outside.
    """
    import math
    from match_news import content_words, score_headline

    # `market` is everywhere; `microstrategy` is not.
    # `sell` as well as `sells`: a term MISSING from the table falls back to
    # default_idf, which is deliberately high (an unseen term is rare), so a
    # toy table omitting a common word makes it look distinctive and the
    # comparison measures the omission instead of the weighting.
    idf = {"market": math.log(400_000 / 90_000), "sell": math.log(400_000 / 40_000),
           "sells": math.log(400_000 / 40_000), "update": math.log(400_000 / 80_000),
           "traders": math.log(400_000 / 30_000), "strength": math.log(400_000 / 20_000),
           "filing": math.log(400_000 / 15_000), "shows": math.log(400_000 / 50_000),
           "bitcoin": math.log(400_000 / 900), "microstrategy": math.log(400_000 / 40)}
    q = content_words("Will MicroStrategy sell any Bitcoin by May 31?") | {"market"}

    ON = "MicroStrategy sells bitcoin, filing shows"
    GEN = "Market update: traders sell into strength"   # shares market+sell
    on_topic = score_headline(q, ON, "", idf)
    generic = score_headline(q, GEN, "", idf)
    assert on_topic > 3 * generic, (
        f"distinctive match {on_topic:.3f} should dominate generic "
        f"{generic:.3f}; without that the shortlist is noise"
    )

    # And flat scoring must NOT have that property -- otherwise this test
    # would pass even with the bug still present.
    flat_on = score_headline(q, ON, "", None)
    flat_gen = score_headline(q, GEN, "", None)
    assert flat_on == flat_gen, (
        f"flat scoring gives {flat_on:.3f} vs {flat_gen:.3f}; it must rate "
        "these EQUALLY for this test to demonstrate what IDF fixed -- the "
        "first version used a headline sharing no words at all, which flat "
        "scoring separated for free"
    )


def test_an_unseen_term_is_treated_as_rare_not_as_free():
    """A term absent from the idf table is distinctive, not worthless."""
    from match_news import content_words, score_headline
    idf = {"market": 0.5}
    q = content_words("Will Zelenskyy wear a suit?")
    hit = score_headline(q, "Zelenskyy appears in a suit at the summit", "", idf)
    assert hit > 0.3, f"unseen distinctive terms scored {hit:.3f}, too low"


# --- dedup -----------------------------------------------------------------
#
# 48% of shortlist rows were exact-duplicate headlines, so a top-40 cap was
# really a top-20 of distinct stories, and the repeated text read as emphasis.

def test_wire_prefixes_collapse_to_one_key():
    from match_news import canon_headline
    base = canon_headline("Soccer-Reaction to PSG's 5-0 win over Inter Milan")
    for variant in (
        "UPDATE 1-Soccer-Reaction to PSG's 5-0 win over Inter Milan",
        "RPT-Soccer-Reaction to PSG's 5-0 win over Inter Milan",
        "CORRECTED-Soccer-Reaction to PSG's 5-0 win over Inter Milan",
    ):
        assert canon_headline(variant) == base, variant


def test_exact_republication_collapses():
    from match_news import dedup_candidates
    h = "Newscasts - Closure of Strait of Hormuz piles misery on sailors"
    rows = [{"headline": h, "score": 0.19, "ts": i} for i in range(3)]
    assert len(dedup_candidates(rows)) == 1


def test_truncated_allcaps_alert_collapses_into_the_full_story():
    """The real shape: the alert is the wire story cut off mid-sentence."""
    from match_news import dedup_candidates
    full = ("South Korea's Choi asks citizens to accept and respect the "
            "upcoming Constitutional Court ruling on the president")
    alert = ("SOUTH KOREA'S CHOI: ASKS CITIZENS TO ACCEPT AND RESPECT "
             "UPCOMING CONSTITUTIONAL COURT RULING ON")
    out = dedup_candidates([{"headline": alert, "score": 0.26, "ts": 1},
                            {"headline": full, "score": 0.20, "ts": 2}])
    assert len(out) == 1
    # The fuller headline wins, but keeps the better row's rank.
    assert out[0]["headline"] == full
    assert out[0]["score"] == 0.26


def test_distinct_short_headlines_sharing_a_few_words_survive():
    """Without the min_prefix_words guard, subsumption would overcollapse."""
    from match_news import dedup_candidates
    rows = [{"headline": "Fed cuts rates", "score": 0.3, "ts": 1},
            {"headline": "Fed cuts rates by 25 bps as inflation cools",
             "score": 0.2, "ts": 2}]
    assert len(dedup_candidates(rows)) == 2


def test_dedup_runs_before_the_cap_so_the_shortlist_keeps_its_depth():
    """The bug being fixed: dedup after truncation leaves < top_k stories."""
    import match_news as mn
    rows = []
    for i in range(5):
        rows += [{"headline": f"Story number {i} about the market today",
                  "score": 0.9 - i * 0.01, "ts": i},
                 {"headline": f"UPDATE 1-Story number {i} about the market today",
                  "score": 0.9 - i * 0.01, "ts": i}]
    kept = mn.dedup_candidates(rows)[:5]
    assert len(kept) == 5
    assert len({mn.canon_headline(r["headline"]) for r in kept}) == 5


def test_dedup_preserves_score_order():
    from match_news import dedup_candidates
    rows = [{"headline": f"Distinct story {i} regarding policy", "score": s,
             "ts": i} for i, s in enumerate((0.9, 0.5, 0.3))]
    out = dedup_candidates(rows)
    assert [r["score"] for r in out] == [0.9, 0.5, 0.3]


def test_blank_headlines_are_dropped_not_merged():
    from match_news import dedup_candidates
    rows = [{"headline": "", "score": 0.9, "ts": 0},
            {"headline": "   ", "score": 0.8, "ts": 1},
            {"headline": "A real headline about the vote", "score": 0.7, "ts": 2}]
    out = dedup_candidates(rows)
    assert len(out) == 1 and out[0]["headline"].startswith("A real")


# ── the chain's timestamp is the experiment ─────────────────────────────────
class TestChainCollapsesToFirstPublication:
    """`build_events` snaps t0 backward to the last price at or before the
    trigger. If a chain is timestamped at "UPDATE 2-" instead of its first
    take, t0 lands after the market already learned the news, p0 contains it
    and the forward move is noise -- the experiment measures nothing.

    An earlier dedup_candidates upgraded to the fuller headline with
    ``{**r, "score": ...}``, which carried the LATER row's ts along with its
    text. 28.8% of built events were triggered by an UPDATE/RPT article.
    """

    ORIG = "Impeachment trial of South Korea Yoon adjourned after he does not"
    LATE = ("UPDATE 2-Impeachment trial of South Korea Yoon adjourned after "
            "he does not attend hearing")

    def _chain(self):
        # Sorted as `shortlist` sorts: by (-score, ts). The LATE row scores
        # higher, so it is seen FIRST -- the case that a guard on the upgrade
        # branch alone does not catch.
        return [
            {"ts": "2025-01-07T15:00:00.000Z", "headline": self.LATE,
             "body": "late", "score": 0.9},
            {"ts": "2025-01-07T09:30:00.000Z", "headline": self.ORIG,
             "body": "orig", "score": 0.8},
        ]

    def test_it_collapses_to_one_row(self):
        assert len(dedup_candidates(self._chain())) == 1

    def test_the_timestamp_is_the_first_publication(self):
        out = dedup_candidates(self._chain())
        assert out[0]["ts"] == "2025-01-07T09:30:00.000Z", (
            "t0 must be when the market learned the news, not when the wire "
            "last revised the story")

    def test_it_does_not_import_text_written_after_t0(self):
        """The UPDATE is written with knowledge the market lacked at t0.
        Stamping it at 09:30 would hand the model the future."""
        out = dedup_candidates(self._chain())
        assert not out[0]["headline"].startswith("UPDATE"), \
            "late headline carried back to an early timestamp"
        assert out[0]["body"] == "orig", \
            "late body carried back to an early timestamp"

    def test_it_still_keeps_the_better_rank(self):
        assert dedup_candidates(self._chain())[0]["score"] == 0.9

    def test_the_fuller_text_still_wins_inside_the_grace_window(self):
        """Prefix subsumption must keep working: the alert and the story it
        truncates arrive within minutes, and the fuller one carries more."""
        out = dedup_candidates([
            {"ts": "2025-03-02T10:04:00.000Z", "body": "full", "score": 0.9,
             "headline": "Central bank holds rates steady as inflation cools "
                         "further this quarter"},
            {"ts": "2025-03-02T10:00:00.000Z", "body": "alert", "score": 0.7,
             "headline": "CENTRAL BANK HOLDS RATES STEADY AS INFLATION"},
        ])
        assert len(out) == 1
        assert out[0]["ts"] == "2025-03-02T10:00:00.000Z"
        assert out[0]["body"] == "full", \
            "the grace window must still admit the alert's own full story"

    def test_a_long_chain_collapses_to_its_earliest_member(self):
        """Updates well outside the grace window lend neither ts nor text."""
        out = dedup_candidates([
            {"ts": "2025-06-01T17:00:00.000Z", "body": "u1", "score": 0.95,
             "headline": "UPDATE 1-Parliament passes the contested pension "
                         "reform bill today"},
            {"ts": "2025-06-01T23:00:00.000Z", "body": "u2", "score": 0.90,
             "headline": "UPDATE 2-Parliament passes the contested pension "
                         "reform bill today after debate"},
            {"ts": "2025-06-01T11:00:00.000Z", "body": "orig", "score": 0.60,
             "headline": "Parliament passes the contested pension reform bill"},
        ])
        assert len(out) == 1
        assert out[0]["ts"] == "2025-06-01T11:00:00.000Z"
        assert out[0]["body"] == "orig"
        assert out[0]["score"] == 0.95

    def test_the_grace_window_is_what_decides_the_text(self):
        """The boundary itself, so a change to TEXT_GRACE_S shows up here
        rather than as a silent shift in what the judge reads."""
        from match_news import TEXT_GRACE_S

        def chain(gap_s):
            import datetime as dt
            t0 = dt.datetime(2025, 6, 1, 11, 0, tzinfo=dt.timezone.utc)
            late = t0 + dt.timedelta(seconds=gap_s)
            fmt = "%Y-%m-%dT%H:%M:%S.000Z"
            return dedup_candidates([
                {"ts": late.strftime(fmt), "body": "late", "score": 0.9,
                 "headline": "Parliament passes the contested pension reform "
                             "bill today after a long debate"},
                {"ts": t0.strftime(fmt), "body": "orig", "score": 0.6,
                 "headline": "Parliament passes the contested pension reform "
                             "bill"},
            ])

        inside = chain(TEXT_GRACE_S - 60)
        outside = chain(TEXT_GRACE_S + 60)
        assert inside[0]["body"] == "late", \
            "a donor inside the window must still cure the empty body"
        assert outside[0]["body"] == "orig", \
            "a donor outside the window must not lend text"
        # The timestamp is the earliest either way -- only text is gated.
        assert inside[0]["ts"] == outside[0]["ts"] == \
            "2025-06-01T11:00:00.000Z"

    def test_distinct_stories_do_not_collapse(self):
        out = dedup_candidates([
            {"ts": "2025-04-01T08:00:00.000Z", "body": "", "score": 0.9,
             "headline": "France announces new defence budget for the year"},
            {"ts": "2025-04-01T09:00:00.000Z", "body": "", "score": 0.8,
             "headline": "Brazil central bank raises benchmark rate again"},
        ])
        assert len(out) == 2

    def test_an_unparseable_timestamp_fails_closed(self):
        """Unknown age must not license borrowing text from that member."""
        out = dedup_candidates([
            {"ts": "not-a-timestamp", "body": "late", "score": 0.9,
             "headline": "UPDATE 2-Parliament passes the contested pension "
                         "reform bill today after debate"},
            {"ts": "2025-06-01T11:00:00.000Z", "body": "orig", "score": 0.6,
             "headline": "Parliament passes the contested pension reform bill"},
        ])
        assert len(out) == 1
        assert out[0]["body"] == "orig", "borrowed text of unknown age"
