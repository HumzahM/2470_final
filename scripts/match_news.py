#!/usr/bin/env python3
"""Attach the news that plausibly moved each market, in two stages.

STAGE 1, here: cheap lexical retrieval. For each jump window, pull the day's
headlines and rank them by overlap with the market question's content words.
~5,000 Reuters stories a day means a 3-day window is ~15,000 headlines, far
too many to hand an LLM, so this cuts it to a shortlist.

STAGE 2, a separate model call: give the shortlist and the question to a
cheap model and ask WHICH headlines bear on the question, with a one-line
reason. Lexical overlap alone cannot do this -- "Will Zelenskyy wear a suit
before July?" shares no content word with the headline that settles it --
and hand-written keyword rules would need a rule per market.

WHY THE SPLIT. The shortlist is auditable and deterministic, so when a
selection looks wrong it can be traced to retrieval or to the model rather
than to an opaque pipeline. The rationale is kept for the same reason: a
matcher choosing on hindsight (picking the headline that names the OUTCOME)
would silently turn this into an oracle, and the only defence is being able
to read what it chose and why.

Events with no plausible news are DROPPED, not fed through with whatever
ranked highest. An example whose evidence does not explain its move teaches
the model that prices jump for no reason.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re

STOP = set("""a an the of to in on for and or but with without is are was were be been
will would shall should may might can could do does did by at from as that this these
those it its if then than there their they them he she his her who whom which what
when where why how any all not no nor so such only own same too very just about into
over under again further more most other some only before after during above below up
down out off any both each few own s t don now""".split())


def content_words(text: str) -> set[str]:
    """The words worth matching on: alphanumeric, not stop, length >= 3."""
    return {w for w in re.findall(r"[A-Za-z0-9']+", (text or "").lower())
            if len(w) >= 3 and w not in STOP}


def build_idf(news, sample: int = 400_000) -> tuple[dict[str, float], int]:
    """Inverse document frequency over the news index headlines.

    WITHOUT this the retrieval is worthless, and it is worth saying exactly
    how it failed because the output looked fine. Scoring every matched word
    equally, "MicroStrategy sells any Bitcoin by May 31, 2026?" returned
    "LIVE MARKETS-Thursday is Friday's warm-up act", "Legrand beats
    forecasts" and "NATGAS PIPELINE CRITICAL NOTICE" as its top three --
    matched on `market`, `data`, `update`, words that appear in thousands of
    headlines a day. Every one of 368 events hit the shortlist cap and none
    was dropped for lack of news, which is what a matcher that matches
    everything looks like from the outside.

    Distinctive terms are what identify a story, so terms are weighted by
    log(N/df). `microstrategy` then outweighs `market` by an order of
    magnitude and the generic headlines fall away.
    """
    import collections
    import math
    df = collections.Counter()
    n = 0
    for head in news["headline"].head(sample):
        n += 1
        for w in content_words(head):
            df[w] += 1
    return {w: math.log(n / c) for w, c in df.items() if c > 0}, n


def score_headline(words: set[str], headline: str, body: str = "",
                   idf: dict | None = None, default_idf: float = 8.0) -> float:
    """IDF-weighted overlap, headline weighted above body.

    Normalised by the question's own total IDF mass, so a long question is
    not automatically a better match than a short one.
    """
    if not words:
        return 0.0
    w_of = (lambda t: idf.get(t, default_idf)) if idf else (lambda t: 1.0)
    total = sum(w_of(t) for t in words) or 1.0
    h = content_words(headline)
    b = content_words(body)
    hit_h = sum(w_of(t) for t in words & h)
    hit_b = sum(w_of(t) for t in words & b)
    return (2.0 * hit_h + 1.0 * hit_b) / (2.0 * total)


#: Reuters ships the same story many times: a sentence-case wire piece, an
#: ALLCAPS alert that is usually a TRUNCATED prefix of it, and "UPDATE n-"
#: revisions. 48% of shortlist rows were exact-duplicate headlines, so the
#: top-40 cap was really a top-20 of distinct stories. These prefixes are
#: stripped only to build a dedup KEY -- the displayed headline keeps them.
_WIRE_PREFIX = re.compile(
    r"^(?:(?:UPDATE|WRAPUP|RPT|CORRECTED|REFILE|EXCLUSIVE|TABLE|FACTBOX"
    r"|TIMELINE|POLL|REUTERS POLL|INSTANT VIEW|NEWSMAKER|HIGHLIGHTS"
    r"|BREAKINGVIEWS|ANALYSIS|Newscasts)\b[\s-]*\d*\s*[-:]\s*)+",
    re.I)


def canon_headline(headline: str) -> str:
    """Dedup key: wire prefixes dropped, case/punctuation/stopwords flattened.

    Stopwords go because the ALLCAPS alert and the wire story it truncates
    disagree on function words -- the alert reads "RESPECT UPCOMING COURT
    RULING ON" where the story reads "respect THE upcoming court ruling on
    THE president". Keying on content words alone lets the prefix test see
    that one is the other, cut short.
    """
    h = _WIRE_PREFIX.sub("", headline or "")
    h = re.sub(r"[^a-z0-9 ]+", " ", h.lower())
    return " ".join(t for t in h.split() if t not in STOP)


#: How late a chain member may be and still lend its TEXT to the collapsed
#: row. The timestamp is always the chain's earliest; this bounds only the
#: TEXT, which would otherwise be prose written well after t0 and stamped as
#: though it had been available then. The window is 24-72h, so a donor days
#: later is describing the outcome.
#:
#: ONE HOUR, and the number is a trade between two measured things rather
#: than a preference. Against it: an audit found 44% of judged rows had an
#: empty body, because first publication is the headline-only ALLCAPS snap
#: and the written-through story follows -- that cure needs a window wide
#: enough to reach the story. For it: over 145,760 chains in one month, body
#: upgrades land within 15 min 87.6% of the time and within 1h 95.2%, while
#: the tail runs to 168 hours. An hour keeps essentially all of the audited
#: cure and still refuses the 6h-168h donors, which are the damaging ones.
#: 15 minutes was tried first and was too tight: it broke the empty-body
#: tests, which encode the audit at a realistic 1-hour alert-to-story gap.
TEXT_GRACE_S = 3600


def _ts_epoch(ts):
    """Seconds since the epoch for an index timestamp, or None.

    The index stores ``2026-05-01T00:00:00.000Z``. Returns None rather than
    0.0 when a value will not parse, because callers treat None as "cannot
    show this member is close in time" and fall back to the SAFE branch --
    a 0.0 would read as 1970 and make every member look far away, which is
    also safe but for the wrong reason and impossible to debug.
    """
    # Plain numbers are epoch seconds already. The index never stores one,
    # but tests and any caller holding a parsed series do, and rejecting
    # them made this fail closed on data that was perfectly orderable.
    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
        return float(ts)
    if isinstance(ts, str):
        try:
            return dt.datetime.fromisoformat(ts.replace("Z", "+00:00")) \
                .timestamp()
        except ValueError:
            return None
    try:
        return float(ts.timestamp())
    except (AttributeError, TypeError, ValueError):
        return None


def dedup_candidates(rows, min_prefix_words: int = 6,
                     text_grace_s: int = TEXT_GRACE_S):
    """Collapse republished stories to ONE row per chain.

    The collapsed row carries:

    * ``ts``    -- the chain's FIRST publication time;
    * text      -- the fullest headline among members published within
                   ``text_grace_s`` of that first publication;
    * ``score`` -- the rank of the best-scoring member, since ``rows``
                   arrives sorted and the first sighting set the rank.

    Exact canonical matches collapse. So does PREFIX SUBSUMPTION, because
    the ALLCAPS alert is typically the wire story cut off mid-sentence
    ("...CONSTITUTIONAL COURT RULING ON"); keeping both spends two
    shortlist slots on one story and makes the prompt read as repeated
    emphasis.

    THE TIMESTAMP IS THE EXPERIMENT. `build_events` snaps t0 backward to
    the last price at or before the trigger, so timestamping a chain at
    "UPDATE 2-" puts t0 hours after the market learned the news: p0
    already contains it and the forward move is noise. An earlier version
    of this function did exactly that -- it upgraded to the fuller
    headline with ``{**r, "score": ...}``, which carried the later row's
    ``ts`` along with its text. Measured on 2026-11-12, 28.8% of built
    events were triggered by an UPDATE/RPT article, which is what that
    defect looks like from the far end.

    Resolving per chain rather than per upgrade matters: ``rows`` is
    sorted by (-score, ts), so the member seen FIRST is the best-scoring
    one and may itself be the late update. Guarding only the upgrade
    branch left that case keeping the late text.

    ``min_prefix_words`` guards the subsumption rule: two genuinely
    distinct short headlines can share a few opening words, so
    subsumption only applies once the shorter key is itself substantial.
    """
    chains: list[list] = []
    canons: list[str] = []
    for r in rows:
        c = canon_headline(r.get("headline", ""))
        if not c:
            continue
        hit = None
        for i, k in enumerate(canons):
            if c == k:
                hit = i
                break
            shorter = c if len(c) <= len(k) else k
            if (len(shorter.split()) >= min_prefix_words
                    and (k.startswith(c) or c.startswith(k))):
                hit = i
                break
        if hit is None:
            chains.append([r])
            canons.append(c)
        else:
            chains[hit].append(r)
            if len(c) > len(canons[hit]):
                canons[hit] = c

    out = []
    for members in chains:
        first = min(members, key=lambda m: m["ts"])
        e_first = _ts_epoch(first["ts"])

        def near(m, _e=e_first):
            e = _ts_epoch(m["ts"])
            return e is not None and _e is not None \
                and abs(e - _e) <= text_grace_s

        # Fails closed: an unparseable timestamp keeps the first member's
        # own text rather than borrowing from a member of unknown age.
        eligible = [m for m in members if near(m)] or [first]
        donor = max(eligible,
                    key=lambda m: len(canon_headline(m.get("headline", ""))))
        out.append({**donor, "ts": first["ts"], "score": members[0]["score"]})
    return out


def shortlist(event: dict, day_frames, top_k: int, min_score: float,
              idf: dict | None = None):
    """Best ``top_k`` stories in the event's window, above ``min_score``."""
    words = content_words(event.get("question", "")) | \
        content_words(event.get("description", "")[:300])
    out = []
    for df in day_frames:
        for r in df.itertuples(index=False):
            # The window is half-open (t0, t1]: news published AT t0 is
            # already in the price the model is given, so including it would
            # leak the prior's own cause into the evidence.
            if not (event["window_start"] < r.ts <= event["window_end"]):
                continue
            s = score_headline(words, r.headline, r.body, idf)
            if s >= min_score:
                out.append({"ts": r.ts, "headline": r.headline,
                            "body": r.body[:400], "score": round(s, 4)})
    out.sort(key=lambda x: (-x["score"], x["ts"]))
    # Dedup BEFORE the cap: collapsing afterwards would leave the shortlist
    # shallower than top_k, which is exactly the bug this fixes.
    return dedup_candidates(out)[:top_k]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", default="data/market_moves/events.jsonl")
    ap.add_argument("--news-index", default="data/news_index")
    ap.add_argument("--out", default="data/market_moves/events_with_news.jsonl")
    ap.add_argument("--top-k", type=int, default=40)
    # Raised with the switch to IDF weighting: under flat scoring 0.12 kept
    # everything, and "0 dropped for none" across 368 events was the symptom.
    ap.add_argument("--min-score", type=float, default=0.18)
    a = ap.parse_args(argv)

    import pandas as pd
    files = sorted(pathlib.Path(a.news_index).glob("*.parquet"))
    if not files:
        print(f"no news index under {a.news_index}; run index_refinitiv.py first")
        return 1
    news = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(f"news index: {len(news):,} stories, {news['day'].nunique()} days, "
          f"{news['day'].min()}..{news['day'].max()}")
    idf, n_docs = build_idf(news)
    print(f"idf over {n_docs:,} headlines, {len(idf):,} terms; "
          f"e.g. " + ", ".join(
              f"{t}={idf.get(t, 0):.1f}" for t in
              ("market", "update", "bitcoin", "microstrategy") if t in idf))
    by_day = {d: g for d, g in news.groupby("day")}

    events = [json.loads(l) for l in open(a.events)]
    print(f"events: {len(events)}")
    kept, dropped = [], 0
    for e in events:
        days = sorted({e["window_start"][:10], e["window_end"][:10]})
        # every calendar day the window touches
        import datetime as dt
        d0 = dt.date.fromisoformat(days[0]); d1 = dt.date.fromisoformat(days[-1])
        frames = [by_day[k] for k in
                  ((d0 + dt.timedelta(n)).isoformat() for n in range((d1 - d0).days + 1))
                  if k in by_day]
        sl = shortlist(e, frames, a.top_k, a.min_score, idf)
        if not sl:
            dropped += 1
            continue
        kept.append({**e, "candidates": sl})
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for e in kept:
            fh.write(json.dumps(e) + "\n")
    print(f"\n{len(kept)} events with candidate news, {dropped} dropped for none")
    if kept:
        n = [len(e["candidates"]) for e in kept]
        print(f"  candidates per event: median {sorted(n)[len(n)//2]}, max {max(n)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
