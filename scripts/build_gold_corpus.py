#!/usr/bin/env python3
"""A hand-checkable corpus where the DIRECTION is not a forecast.

WHY. Every null in the market leg is ambiguous between two very different
readings: the corpus carries no article->move signal, or the model cannot use
signal that is there. Nothing measured so far separates them, because there
has never been a subset on which a competent reader would obviously get the
direction right. This builds one, so the apparatus can be checked against a
case where the answer is known.

THIS CORPUS IS OUTCOME-CONDITIONED AND PERMANENTLY STARRED. `--min-move` and
`--resolved-endpoint` read `p_after`. That is deliberate -- "the magnitude
should be obvious at least in hindsight" is a statement about the outcome and
cannot be had any other way -- but it means NO NUMBER FROM THIS CORPUS IS A
BENCHMARK NUMBER. It is a positive control and a teaching set. "The model
beats hold here" would be circular and must never be written down.

WHAT IS *NOT* OUTCOME-CONDITIONED, AND WHY IT CARRIES THE WEIGHT. The claim
that the direction is obvious comes from the `relation` both judges give the
trigger article -- whichever of --want they agree on; v5 is SETTLES|SHIFTS,
274 of 290 rows SHIFTS -- agreed by TWO INDEPENDENT JUDGES. The judge
sees the article and the market's question and criteria, never a price
(`judge_vllm.build_prompt`), so that part is a statement about the prompt's
information set, like the price-ladder exclusion.

WHY CONSENSUS, AND NOT THE BETTER JUDGE. There is no better judge. On 49
trigger pairs that Sonnet also labelled, Qwen3-4B-Instruct-2507 agreed 65% and
Qwen3-30B-A3B-Instruct-2507 agreed 63%; the two open judges agree with EACH
OTHER on direction only 56%, which is near chance for a three-way label. Their
`relation` agreement is 73%, and requiring both to say SETTLES cut 1,025 and
854 single-judge calls down to 474 -- a precision filter built from two
unreliable instruments rather than a trust placed in either.

DIRECTION LABELS ARE NOT USED AT ALL. An earlier cut required the judge's
UP/DOWN to match the realised move. That discarded 5,050 of 11,959 events
(the 4B commits wrongly 42% of the time) while KEEPING ones it got right by
luck -- "Will Trump remove FBI director Wray?" at 0.895 -> 0.004 on an article
about a different official retiring, and "Brown University shooter arrested?"
at 0.805 -> 0.027 on "SUSPECT IDENTIFIED", which should push the other way.

QUESTION SHAPES THAT ARE EXCLUDED BY NAME. A margin bucket is the clearest
case: "Will Lee Jae-myung win by between 5-8%?" went 0.025 -> 0.942 on an exit
poll showing a 12.4% margin -- unambiguously good news for the candidate and
the WRONG direction for the bucket. Those questions test precision, not
direction, which is the confusion this corpus exists to remove. Counting
markets go for the reason the price ladders went: the tally is not in the
prompt.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from build_judge_candidates import article_id          # noqa: E402
from filter_flash_events import trigger_entry          # noqa: E402

#: Precision questions, not direction questions. See the module docstring.
BUCKET = re.compile(
    r"\d+\s*[-–]\s*\d+\s*%"            # "5-8%"
    r"|\bby\s+\d+(\.\d+)?\s*%"         # "by 4%"
    r"|\bby\s+\d+\s*or\s+more"         # "by 40 or more seats"
    r"|\bbetween\s+\d"                 # "between 25 and 30"
    r"|\b\d+\s*or\s+(?:more|fewer|less)"
    r"|\bwin\s+by\b|\bmargin\b", re.I)

#: A tally the prompt never carries.
COUNTING = re.compile(r"ships?\s+transit|transits?\s+of|average\s+daily", re.I)


def relation(v) -> str:
    return ((v or {}).get("relation") or "").upper()


def load_verdicts(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            for v in r.get("verdicts") or []:
                out[(r["article_id"], str(v.get("market_id")))] = v
    return out


def key_of(ev):
    tr = trigger_entry(ev)
    ts, hl = tr.get("ts"), tr.get("headline")
    if not ts or not hl:
        return None, tr
    return (article_id(ts, hl), str(ev["market_id"])), tr


def load_curation(path):
    """``{event_id: {"reason": ..., "note": ...}}`` from a hand-review file.

    The record is the point. Every drop below is a judgement *I* made by
    reading one row, and a judgement nobody can audit is worth nothing -- so
    the reason and the note travel with the event id, and overturning a drop
    is deleting one entry and rebuilding.
    """
    d = json.loads(pathlib.Path(path).read_text())
    if not isinstance(d, dict):
        raise SystemExit(f"{path}: expected an object keyed by event_id")
    for k, v in d.items():
        if not isinstance(v, dict) or not v.get("reason"):
            raise SystemExit(f"{path}: {k} has no reason; a silent drop is "
                             "not a curation record")
    return d


def select(events, judges, *, want=("SETTLES",), min_move=0.10,
           resolved=True, max_pre_move=0.12, per_cluster=2,
           direction_consensus=False, want_magnitude=None,
           judges_right=False, exclude=None, drop_resolved=None):
    """``(kept, stats)``. `judges` is a list of verdict dicts; ALL must agree.

    `direction_consensus` and `want_magnitude` are T0-ONLY and carry no star:
    they ask whether the judges AGREE with each other, never whether they
    agreed with the outcome. Two independent judges that match sonnet only
    65% and 63% of the time, and each other 56%, nonetheless pick out the
    unambiguous cases when they converge -- and requiring convergence costs
    nothing in validity.

    They exist because SETTLES alone is too narrow. Of 72,285 events only
    ~3,500 carry a SETTLES trigger, and most of those were pre-priced or
    barely moved, leaving 59. Worse, SETTLES misses the obvious-by-reading
    cases: "UPDATE 1-Netflix misses earnings targets after tax dispute in
    Brazil" against "Will Netflix (NFLX) beat quarterly earnings?" is labelled
    SHIFTS, and its direction could not be plainer.
    """
    st = collections.Counter()
    scored = []
    for ev in events:
        st["events"] += 1
        k, tr = key_of(ev)
        if k is None:
            st["x no trigger article"] += 1
            continue
        vs = [j.get(k) for j in judges]
        if any(v is None for v in vs):
            st["x not judged by all"] += 1
            continue
        rels = {relation(v) for v in vs}
        if len(rels) != 1 or rels.pop() not in want:
            st["x no consensus on relation"] += 1
            continue
        if direction_consensus:
            ds = {(v.get("direction") or "").upper() for v in vs}
            if len(ds) != 1 or ds.pop() not in ("UP", "DOWN"):
                st["x no consensus on direction"] += 1
                continue
        if want_magnitude:
            ms = {(v.get("magnitude") or "").upper() for v in vs}
            if len(ms) != 1 or ms.pop() not in want_magnitude:
                st["x no consensus on magnitude"] += 1
                continue
        q = ev.get("question") or ""
        if BUCKET.search(q):
            st["x margin/bucket question"] += 1
            continue
        if COUNTING.search(q):
            st["x counting market"] += 1
            continue
        pm = ev.get("pre_move_24h")
        if max_pre_move is not None and (pm is None or pm > max_pre_move):
            st["x pre-moved or unmeasured"] += 1
            continue
        mv = ev["p_after"] - ev["p_before"]
        if judges_right:                            # OUTCOME-CONDITIONED
            # The agreed direction must be the one the market actually took.
            # Rejected for the BENCHMARK filter, where it would have made the
            # direction claim circular. Required here, because this corpus is
            # already starred and its defining property IS "a competent reader
            # gets the direction the market took".
            #
            # Reading 26 rows built without it showed why. Three were
            # anti-intuitive -- "HIGH TURNOUT IS RESULT OF FIDESZ MOBILISATION"
            # against "Fidesz win at least 70 seats?" went 0.695 -> 0.006, and
            # "Oil tumbles as US and Iran seen moving CLOSER to deal" against
            # "permanent peace deal?" went 0.625 -> 0.009. Both judges agreed
            # and both were wrong, so direction consensus alone cannot see it.
            ds = {(v.get("direction") or "").upper() for v in vs}
            d = ds.pop() if len(ds) == 1 else None
            if d not in ("UP", "DOWN") or (1 if d == "UP" else -1) * mv <= 0:
                st["x judges read it the other way"] += 1
                continue
        if abs(mv) < min_move:                      # OUTCOME-CONDITIONED
            st["x move below threshold"] += 1
            continue
        if resolved and not (ev["p_after"] <= 0.08   # OUTCOME-CONDITIONED
                             or ev["p_after"] >= 0.92):
            st["x endpoint not resolved"] += 1
            continue
        scored.append((abs(mv), ev, tr, vs))
    # cluster diversity: the corpus must not be three Hormuz clusters again
    kept, per = [], collections.Counter()
    for _, ev, tr, vs in sorted(scored, key=lambda x: -x[0]):
        c = ev["cluster_id"]
        if per_cluster and per[c] >= per_cluster:
            st["x cluster quota"] += 1
            continue
        per[c] += 1
        kept.append((ev, tr, vs))

    # Hand curation runs LAST -- after the quota, not before it. The quota is
    # computed on the rows a reader actually read, so removing one does NOT
    # promote the row the quota had rejected: a promoted row would be an
    # unreviewed event entering a corpus whose entire claim is that every
    # event in it was read. My own test caught this; the first version
    # filtered `scored` and silently promoted.
    # Markets that RESOLVE inside the window, to p_after >= 1-eps or <= eps,
    # come out for the same reason: once a market is settled the remaining
    # question is not "how far does this news move the price", it is "did the
    # reader see the result". They also carry the log-loss pathology -- the
    # metric is unbounded at the boundary, so 5 wrong pinned answers cost
    # +6.54 nats against 57 right ones capped at -1.36.
    #
    # Like curation, this runs AFTER the quota. Applied before it, dropping a
    # resolved row would promote whichever candidate the quota had rejected,
    # and that row was never read.
    if drop_resolved is not None:
        n = len(kept)
        kept = [x for x in kept
                if drop_resolved < x[0]["p_after"] < 1.0 - drop_resolved]
        st[f"x resolved (p_after outside {drop_resolved:g}.."
           f"{1 - drop_resolved:g})"] = n - len(kept)

    exclude = exclude or {}
    if exclude:
        hit = [x[0]["event_id"] for x in kept if x[0]["event_id"] in exclude]
        kept = [x for x in kept if x[0]["event_id"] not in exclude]
        st["x hand-curated out"] = len(hit)
        # Tally the drops that actually FIRED, not the file's contents: a
        # curation file outlives the filters it was written against, and a
        # stale entry must not be reported as a removal it did not make.
        for r, n in collections.Counter(exclude[e]["reason"]
                                        for e in hit).most_common():
            st[f"  - {r}"] = n
    st["KEPT"] = len(kept)
    return kept, st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--verdicts", nargs="+", required=True,
                    help="one or more verdict files; ALL must agree")
    ap.add_argument("--out", required=True)
    ap.add_argument("--review", default="", help="markdown for human review")
    ap.add_argument("--want", nargs="+", default=["SETTLES"])
    ap.add_argument("--min-move", type=float, default=0.10)
    ap.add_argument("--max-pre-move", type=float, default=0.12)
    ap.add_argument("--per-cluster", type=int, default=2)
    ap.add_argument("--no-resolved", action="store_true")
    ap.add_argument("--direction-consensus", action="store_true",
                    help="every judge must give the SAME UP/DOWN. T0-only: it "
                         "asks whether they agree with each other, never "
                         "whether they agreed with the outcome.")
    ap.add_argument("--require-judges-right", action="store_true",
                    help="the agreed direction must match the realised move. "
                         "OUTCOME-CONDITIONED, and the point of this corpus: "
                         "it keeps only events a competent reader gets right. "
                         "Removes anti-intuitive rows and date ladders -- the "
                         "same shutdown article moved 'end November 12?' down "
                         "and 'end November 13?' up.")
    ap.add_argument("--drop-resolved", type=float, default=None,
                    metavar="EPS",
                    help="drop events whose p_after settled outside "
                         "EPS..1-EPS, e.g. 0.005. A settled market no longer "
                         "asks how far the news moves the price, only whether "
                         "the reader saw the result -- and the boundary is "
                         "where log loss is unbounded. OUTCOME-CONDITIONED, "
                         "and applied after the cluster quota so it cannot "
                         "promote an unreviewed row.")
    ap.add_argument("--exclude", default="",
                    help="a hand-curation JSON, {event_id: {reason, note}}. "
                         "Applied after every automated filter, and every "
                         "entry must carry a reason so the drop is auditable.")
    ap.add_argument("--want-magnitude", nargs="*", default=None,
                    help="every judge must give a magnitude in this set, "
                         "e.g. LARGE. Also t0-only.")
    a = ap.parse_args(argv)

    curation = load_curation(a.exclude) if a.exclude else {}
    if curation:
        print(f"hand curation: {len(curation)} drops from "
              f"{pathlib.Path(a.exclude).name}")
    judges = [load_verdicts(p) for p in a.verdicts]
    print(f"{len(judges)} judge(s): " +
          ", ".join(f"{pathlib.Path(p).name}={len(j):,}"
                    for p, j in zip(a.verdicts, judges)))
    events, origin = [], {}
    for s in a.splits:
        tag = "test" if "_test" in pathlib.Path(s).name else "train"
        with open(s) as fh:
            for line in fh:
                e = json.loads(line)
                origin[e["event_id"]] = tag       # KEEP THE HARNESS SPLIT
                events.append(e)
    kept, st = select(events, judges, want=tuple(x.upper() for x in a.want),
                      min_move=a.min_move, resolved=not a.no_resolved,
                      max_pre_move=a.max_pre_move, per_cluster=a.per_cluster,
                      direction_consensus=a.direction_consensus,
                      judges_right=a.require_judges_right, exclude=curation,
                      drop_resolved=a.drop_resolved,
                      want_magnitude=([m.upper() for m in a.want_magnitude]
                                      if a.want_magnitude else None))
    for k, v in st.most_common():
        print(f"  {k:30s} {v:7,}")
    cl = {e["cluster_id"] for e, _, _ in kept}
    print(f"\n{len(kept)} events, {len(cl)} clusters")
    print("  split:", dict(collections.Counter(origin[e['event_id']]
                                               for e, _, _ in kept)))
    print("  category:", dict(collections.Counter(e['category']
                                                  for e, _, _ in kept)))
    up = sum(1 for e, _, _ in kept if e["p_after"] > e["p_before"])
    print(f"  direction: {up} up, {len(kept) - up} down")

    out = pathlib.Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for e, tr, vs in kept:
            fh.write(json.dumps({**e, "gold_split": origin[e["event_id"]],
                                 "gold_trigger_headline": tr.get("headline"),
                                 "gold_judges": [
                                     {"relation": relation(v),
                                      "direction": (v.get("direction") or ""),
                                      "magnitude": (v.get("magnitude") or ""),
                                      "reason": v.get("reason") or ""}
                                     for v in vs]}) + "\n")
    print(f"  -> {out}")

    if a.review:
        cln = lambda s: re.sub(r"\s+", " ", (s or "")).strip()  # noqa: E731
        with open(a.review, "w") as fh:
            fh.write(f"# Gold corpus for review — {len(kept)} events, "
                     f"{len(cl)} clusters\n\n"
                     + (f"Hand-curated: {len(curation)} of "
                        f"{len(kept) + len(curation)} rows that passed the "
                        f"automated filters were removed by reading them "
                        f"(`{pathlib.Path(a.exclude).name}`), for "
                        + ", ".join(f"{n}× {r}" for r, n in collections.Counter(
                            v["reason"] for v in curation.values()).most_common())
                        + ".\n\n" if curation else "")
                     + "**OUTCOME-CONDITIONED AND PERMANENTLY STARRED.** Selected "
                     "partly on the realised move, so it is a positive control "
                     "and a teaching set, never a benchmark.\n\n"
                     # FROM THE FLAGS, not a constant. This sentence used to
                     # say `SETTLES` whatever --want was, and v5 was built with
                     # SETTLES SHIFTS: 274 of its 290 rows are SHIFTS/SHIFTS.
                     f"Direction obviousness rests on both judges giving the "
                     f"trigger article the same relation, one of "
                     f"{' / '.join('`' + w.upper() + '`' for w in a.want)} "
                     f"({', '.join(f'{n}× {r}' for r, n in collections.Counter(vs[0].get('relation', '?').upper() for _, _, vs in kept).most_common())}) "
                     f"— a t0-only property. Read the article body, not just "
                     f"the headline: the eval prompt carries up to 2,000 characters of "
                     f"it.\n\n"
                     "| # | keep? | split | p0 → p1 | question | trigger headline |\n"
                     "|--:|:--:|---|---|---|---|\n")
            for i, (e, tr, vs) in enumerate(kept, 1):
                fh.write(f"| {i} |  | {origin[e['event_id']]} | "
                         f"{e['p_before']:.3f} → {e['p_after']:.3f} "
                         f"({e['p_after'] - e['p_before']:+.3f}) | "
                         f"{cln(e['question'])} | {cln(tr.get('headline'))} |\n")
            fh.write("\n---\n\n## Detail\n")
            for i, (e, tr, vs) in enumerate(kept, 1):
                fh.write(f"\n### {i}. `{e['cluster_id']}` · {e['category']} · "
                         f"{origin[e['event_id']]}\n\n"
                         f"**Q:** {cln(e['question'])}\n\n"
                         f"**Market:** {e['p_before']:.3f} → {e['p_after']:.3f} "
                         f"({e['p_after'] - e['p_before']:+.3f}), "
                         f"pre-move 24h {e.get('pre_move_24h')}\n\n"
                         f"**Trigger headline:** {cln(tr.get('headline'))}\n\n")
                body = cln(tr.get("body"))[:700]
                if body:
                    fh.write(f"> {body}\n\n")
                for j, v in zip(a.verdicts, vs):
                    fh.write(f"- `{pathlib.Path(j).name}`: {relation(v)}/"
                             f"{v.get('direction')}/{v.get('magnitude')} — "
                             f"{cln(v.get('reason'))[:200]}\n")
            # Every drop, in full, so a reader can overturn any one of them.
            # A curated corpus whose exclusions are invisible is just a
            # corpus you have to take on trust.
            if curation:
                fh.write(f"\n---\n\n## Dropped by hand — {len(curation)}\n\n"
                         "Delete an entry from the curation file and rebuild "
                         "to put it back.\n\n"
                         "| reason | question | trigger headline | why |\n"
                         "|---|---|---|---|\n")
                for _, v in sorted(curation.items(),
                                   key=lambda kv: (kv[1]["reason"],
                                                   kv[1].get("row", 0))):
                    fh.write(f"| `{v['reason']}` | {cln(v.get('question'))} | "
                             f"{cln(v.get('headline'))} | "
                             f"{cln(v.get('note'))} |\n")
        print(f"  -> {a.review}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
