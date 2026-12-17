#!/usr/bin/env python3
"""Events -> the judge's stage-1 input, so stage 3 can finally be run.

WHY THIS EXISTS. Stage 3 -- the pass that assigns relation/direction/magnitude
to an (article, market) pair -- has never run at scale. On
`split_scaled_h6_test_mv02_noladder` 15,953 of 16,224 evidence items carry
gemma DEFAULTS (direction NONE, magnitude NONE, relation SHIFTS, empty
reason); only 271 carry a real verdict, all from one partial Sonnet run. So
"has a label" currently means "was in that run", under a selection rule
nobody recorded. Judging every pair in the cut removes that confound by
construction.

WHAT THE LABEL IS FOR, AND WHAT IT IS NOT FOR. The judge's DIRECTION has
already been tested as a PREDICTOR and it fails: on the 46 trigger-scorable
events of this cut it is 0.587 [0.395, 0.750] and adds -0.065 [-0.297, +0.138]
over a p_before lookup. This script serves the other use, the one
`judge_label_direction.py` calls legal: the verdict is a FILTER that says
where a directional question is well posed at all. That is the same kind of
statement as the price-ladder exclusion -- about the prompt's information set,
not about the outcome -- and it carries no appendix star.

THE JUDGE NEVER SEES A PRICE. `judge_vllm.build_prompt` is given the article
and the candidate markets' question and resolution criteria. It is not given
p_before, p_after or the move, so a cut made from its verdicts is not
outcome-conditioned. `tests/test_build_judge_candidates.py` pins that: the
emitted rows are asserted to contain no price field at all.

ONE ROW PER ARTICLE, NOT PER EVENT. The judge prompt takes many candidate
markets for one article, which is what makes its instruction prefix reusable.
A news burst fans out across every market in a cluster, so grouping by article
cuts the prompt count by roughly the fan-out -- 3,588 events become far fewer
articles -- and asks each question once instead of once per market.

THE TRIGGER, NOT selected[0]. `selected` is ordered by retrieval score, so its
head is the best-MATCHING article and need not be the one the event is keyed
on. `filter_flash_events.trigger_entry` resolves the real one, and is imported
rather than reimplemented for the same reason it exists.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from filter_flash_events import trigger_entry  # noqa: E402


def article_id(ts: str, headline: str) -> str:
    """Deterministic, so the applier rejoins without a sidecar file.

    A sidecar is one more thing that can go stale between the two halves of a
    two-job pipeline; a hash of the two fields that identify an article cannot.
    """
    h = hashlib.sha1(f"{ts}\x00{headline}".encode()).hexdigest()[:16]
    return f"a{h}"


#: Fields that would make a verdict outcome-conditioned. Never emitted.
FORBIDDEN = ("p_before", "p_after", "move", "post_move_1h", "post_move_24h",
             "pre_move_24h", "pre_move_72h", "window_end")


def build(events, *, per_article_cap: int = 0):
    """``(rows, stats)`` -- stage-1 rows, one per distinct trigger article."""
    arts: dict = {}
    mkts: dict = collections.defaultdict(dict)
    stats = collections.Counter()
    for ev in events:
        stats["events"] += 1
        tr = trigger_entry(ev)
        ts, headline = tr.get("ts"), tr.get("headline")
        if not ts or not headline:
            stats["no trigger article"] += 1
            continue
        aid = article_id(ts, headline)
        if aid not in arts:
            arts[aid] = {"article_id": aid, "ts": ts, "headline": headline,
                         "body": tr.get("body") or ""}
        mid = str(ev["market_id"])
        if mid not in mkts[aid]:
            mkts[aid][mid] = {"market_id": mid,
                              "question": ev.get("question"),
                              "description": ev.get("description") or ""}
        stats["pairs"] += 1
    rows = []
    for aid, art in arts.items():
        cands = list(mkts[aid].values())
        if per_article_cap and len(cands) > per_article_cap:
            stats["articles capped"] += 1
            cands = cands[:per_article_cap]
        rows.append({**art, "candidates": cands})
        stats["articles"] += 1
        stats["candidates emitted"] += len(cands)
    for r in rows:                      # belt and braces, not just a test
        for k in FORBIDDEN:
            assert k not in r, f"{k} must never reach the judge"
            for c in r["candidates"]:
                assert k not in c, f"{k} must never reach the judge"
    return rows, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-article-cap", type=int, default=0,
                    help="max candidate markets per article; 0 = no cap. A "
                         "huge cluster can otherwise make one prompt that "
                         "does not fit the context.")
    a = ap.parse_args(argv)
    events = []
    for s in a.splits:
        with open(s) as fh:
            events += [json.loads(l) for l in fh]
    rows, stats = build(events, per_article_cap=a.per_article_cap)
    out = pathlib.Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{stats['events']:,} events -> {stats['articles']:,} articles, "
          f"{stats['candidates emitted']:,} (article, market) verdicts to make")
    if stats["no trigger article"]:
        print(f"  {stats['no trigger article']:,} events had no resolvable "
              f"trigger article")
    if stats["articles capped"]:
        print(f"  {stats['articles capped']:,} articles capped at "
              f"{a.per_article_cap} candidates")
    cc = collections.Counter(len(r["candidates"]) for r in rows)
    print(f"  candidates per article: min {min(cc)}, median "
          f"{sorted(len(r['candidates']) for r in rows)[len(rows)//2]}, "
          f"max {max(cc)}")
    print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
