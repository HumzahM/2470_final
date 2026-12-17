#!/usr/bin/env python3
"""Group markets that ask near-identical questions.

WHY THIS IS NOT COSMETIC. Polymarket lists serial variants of one question:
nine ids for "Will the US strike Iran next?", fourteen date-specific "next
strike" markets, crude-oil threshold ladders, and the same Fed-meeting
question under two ids. One article matched to fourteen of them yields
fourteen "events" that are near-copies, which

  - overstates n, so every confidence interval is too narrow, and
  - leaks across a train/test split, because the same question appears on
    both sides.

This is the same failure that made the ridge penalty selection meaningless
when eight rollouts of one prompt were split row-wise; the fix there was
prompt-grouped and the fix here is cluster-grouped.

Exact-text dedup does NOT catch it. Normalising punctuation and case finds
353 duplicate groups covering 1,097 markets, and those are mostly sports
scorelines. The serial variants differ exactly where it does not matter: the
date, the threshold, the ordinal.

SO DATES AND NUMBERS ARE STRIPPED before comparing. "Will the US strike Iran
by June 15?" and "Will the US strike Iran next?" collapse; that is the point.
It is deliberately aggressive -- over-merging costs sample size, while
under-merging silently inflates significance, and only one of those is
recoverable.
"""

from __future__ import annotations

import collections
import hashlib
import re

MONTHS = ("january february march april may june july august september "
          "october november december").split()

#: Words that carry no distinguishing content between serial variants.
_FILLER = set("""will the a an of to in on for and or by be is are was were
do does did at from as that this these those it its if then than there their
they them he she his her who whom which what when where why how any all not
no nor so such only own same too very just about into over under again
further more most other some before after during above below up down out off
both each few now next end close closing hit reach above below least more
less than between""".split())

_DATE = re.compile(
    r"\b(" + "|".join(MONTHS) + r")\b\s*\d{0,2}(st|nd|rd|th)?,?\s*(\d{4})?"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\bq[1-4]\b"
    r"|\b(mon|tues|wednes|thurs|fri|satur|sun)day\b",
    re.I)

_NUM = re.compile(r"[\$£€]?\s*\d[\d,.]*\s*%?(k|m|bn|b|t|trillion|billion|million)?",
                  re.I)


def signature(question: str) -> str:
    """The part of a question that distinguishes it from a serial variant.

    Dates, numbers and filler go; what remains is the proposition's subject.
    """
    q = (question or "").lower()
    q = _DATE.sub(" ", q)
    q = _NUM.sub(" ", q)
    q = re.sub(r"[^a-z ]+", " ", q)
    toks = [t for t in q.split() if len(t) > 2 and t not in _FILLER]
    # Order-insensitive: "Trump meets Xi" and "Xi meets Trump" are one
    # question, and sorting is cheaper than a pairwise similarity pass over
    # 32,000 markets.
    return " ".join(sorted(set(toks)))


def cluster_id(sig: str) -> str:
    """The id for one signature, DETERMINISTIC ACROSS PROCESSES.

    This used to be ``abs(hash(sig))``, and ``str.__hash__`` is salted per
    interpreter -- so the same question drew a different id in every build.
    Within one run that is harmless (the grouping is by signature, not by
    id), but every CROSS-FILE join on cluster_id silently found nothing.

    The one that mattered: eval_market_update.py --held-out-against reads
    the cluster_id set out of the RL training events and refuses any event
    sharing one. Two files built minutes apart have disjoint id spaces, so
    the check passed unconditionally -- it printed "held out: 0 of N" over
    a set that was 54% training clusters by question text. A guard that
    cannot fail is worse than no guard, because the run looks audited.

    blake2s keyed on nothing, 8 bytes, same ``c`` + 10 digits shape as
    before so nothing downstream has to care about the width.
    """
    if not sig:
        return "c_empty"
    d = hashlib.blake2s(sig.encode("utf-8"), digest_size=8).digest()
    return f"c{int.from_bytes(d, 'big') % (10 ** 10):010d}"


def cluster(markets) -> dict:
    """``{market_id: cluster_id}``, derived only from question text."""
    groups = collections.defaultdict(list)
    for m in markets:
        groups[signature(m.get("question"))].append(str(m.get("id")))
    out = {}
    for sig in sorted(groups):
        cid = cluster_id(sig)
        for mid in groups[sig]:
            out[mid] = cid
    return out


def cluster_sizes(markets) -> collections.Counter:
    """Distribution of cluster sizes, for reporting."""
    cl = cluster(markets)
    return collections.Counter(collections.Counter(cl.values()).values())
