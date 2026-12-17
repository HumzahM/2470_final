#!/usr/bin/env python3
"""Keep events whose trigger was a FLASH and the FIRST TAKE of its story.

The equity-side filter this mirrors reads ``urgency == 1 and take_seq == 1``
off TRNA. Our wire has ``urgency`` and does not have ``take_seq``, so:

* **urgency == 1** is read straight off the index. It is the Reuters flash,
  the one-line alert sent before any written story. 60.1% of our corpus.
* **take_seq == 1** is reconstructed. A later take announces itself in the
  headline -- ``UPDATE 2-``, ``RPT-``, ``REFILE-``, ``CORRECTED-``,
  ``WRAPUP 1-`` -- so the first take is the member of a story's chain that
  carries no such prefix AND is the earliest member we hold.

WHY THE JOIN IS NEEDED AT ALL. ``retrieve_candidates.iter_articles`` reads
only ``ts, headline, body``; urgency never enters the pipeline, so it cannot
be read off an event. Re-running retrieval to carry it would mean re-judging,
which is the expensive stage. Joining back to the index on the trigger's
timestamp costs one scan and no model calls.

THE JOIN KEY IS THE TIMESTAMP, NOT THE HEADLINE. Chain collapse keeps the
EARLIEST member's ts and may take its text from a fuller member up to
TEXT_GRACE_S later, so an event's headline is not guaranteed to be a string
in the index. Its ``trigger_ts`` is, because that field is copied from the
article. Among the articles at that instant we take the one whose canonical
headline matches the event's, falling back to prefix subsumption, and failing
that report the trigger as UNMATCHED rather than guessing.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from match_news import canon_headline  # noqa: E402

#: A take that announces itself as not-the-first. Mirrors the wire prefixes
#: canon_headline strips, but used here as a SIGNAL rather than noise.
LATER_TAKE = re.compile(
    r"^\s*(RPT|REFILE|CORRECTED|UPDATE\s*\d*|WRAPUP\s*\d*|TABLE|INSTANT VIEW"
    r"|HIGHLIGHTS|TAKE A LOOK|PREVIEW|FACTBOX|TIMELINE|ANALYSIS|EXPLAINER)"
    r"\s*[-:]", re.I)

FLASH_URGENCY = 1


def index_by_ts(index_dir: pathlib.Path, want: set[str]):
    """``{ts: [(headline, urgency), ...]}`` for the timestamps we need."""
    import pandas as pd
    out: dict[str, list] = collections.defaultdict(list)
    for f in sorted(index_dir.glob("*.parquet")):
        d = pd.read_parquet(f, columns=["ts", "headline", "urgency"])
        d = d[d["ts"].astype(str).isin(want)]
        for ts, hl, urg in zip(d["ts"].astype(str), d["headline"].astype(str),
                               d["urgency"]):
            out[ts].append((hl, int(urg)))
    return out


def match_trigger(event_headline: str, rows: list):
    """The index row this event's trigger came from, or None."""
    want = canon_headline(event_headline)
    if not want:
        return None
    best = None
    for hl, urg in rows:
        c = canon_headline(hl)
        if c == want:
            return hl, urg
        shorter = c if len(c) <= len(want) else want
        if (len(shorter.split()) >= 6
                and (c.startswith(want) or want.startswith(c))):
            # Prefer the longest subsuming match, so the alert and the story
            # do not race.
            if best is None or len(c) > len(canon_headline(best[0])):
                best = (hl, urg)
    return best


def trigger_entry(event):
    """The evidence entry for the article that OPENED the event.

    Keyed on ``trigger_ts``, not ``selected[0]``: the selected list is ordered
    by retrieval score, so its head is the best-MATCHING article, which need
    not be the one the event is timestamped on.
    """
    want = event.get("trigger_ts")
    entries = event.get("selected") or event.get("evidence") or []
    for entry in entries:
        if entry.get("ts") == want:
            return entry
    return entries[0] if entries else {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--events", required=True)
    ap.add_argument("--index", default="data/news_index")
    ap.add_argument("--out", default="")
    ap.add_argument("--require-urgency", type=int, default=FLASH_URGENCY,
                    help="-1 to skip the urgency test")
    ap.add_argument("--allow-later-takes", action="store_true",
                    help="keep UPDATE/RPT triggers (the take_seq ablation)")
    # WHY A BODY GATE EXISTS AT ALL. Measured on events_rebuild_h72, judge
    # direction against the realised move:
    #
    #     empty body    551 events   sign agreement 0.503 [0.463,0.543]
    #     body >0       797 events                  0.558 [0.524,0.593]
    #     body >=500    716 events                  0.554 [0.518,0.590]
    #
    # The empty-body slice is at chance; every text slice excludes 0.5. And
    # 98.5% of urgency==1 first takes have an EMPTY body, because a flash is
    # an ALLCAPS one-line alert -- so the urgency filter selects almost
    # exactly the subset with nothing to read. The two gates pull opposite
    # ways and must be settable independently.
    ap.add_argument("--min-body-chars", type=int, default=0,
                    help="drop events whose TRIGGER article body is shorter "
                         "than this (0 = no body test)")
    a = ap.parse_args(argv)

    events = [json.loads(l) for l in open(a.events)]
    want = {e["trigger_ts"] for e in events}
    idx = index_by_ts(pathlib.Path(a.index), want)

    stats = collections.Counter()
    kept = []
    for e in events:
        rows = idx.get(e["trigger_ts"], [])
        hl = (e.get("selected") or e.get("evidence") or [{}])[0] \
            .get("headline", "")
        m = match_trigger(hl, rows)
        if m is None:
            stats["unmatched in index"] += 1
            continue
        index_hl, urg = m
        first_take = not LATER_TAKE.search(index_hl)
        e["trigger_urgency"] = urg
        e["trigger_first_take"] = first_take
        e["trigger_index_headline"] = index_hl
        if a.require_urgency >= 0 and urg != a.require_urgency:
            stats[f"urgency != {a.require_urgency}"] += 1
            continue
        if not first_take and not a.allow_later_takes:
            stats["later take (UPDATE/RPT)"] += 1
            continue
        body_chars = len((trigger_entry(e).get("body") or "").strip())
        e["trigger_body_chars"] = body_chars
        if body_chars < a.min_body_chars:
            stats[f"body < {a.min_body_chars} chars"] += 1
            continue
        kept.append(e)
        stats["kept"] += 1

    print(f"{a.events}: {len(events)} events in")
    for k, v in stats.most_common():
        print(f"   {k:28s} {v:6d}  ({100*v/max(len(events),1):5.1f}%)")
    if a.out:
        with open(a.out, "w") as fh:
            for e in kept:
                fh.write(json.dumps(e) + "\n")
        print(f"-> {a.out}  ({len(kept)} events)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
