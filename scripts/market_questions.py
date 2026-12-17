#!/usr/bin/env python3
"""The forecasting questions: resolved Kalshi and Polymarket markets, one per
market series, with the market's own price the day after it opened as the
benchmark.

THE SELECTION RULE, the same on both venues:

  - a STANDALONE market: on Kalshi its series ticker (e.g. KXTIKTOKSCOTUS) has
    exactly one market, ever; on Polymarket it has no series, is not a
    neg-risk ladder, and is the only market in its event. Ladders, recurring
    series and multi-outcome events are what make market sets niche and
    correlated; a one-market series is a question someone wrote once.
  - settled YES or NO;
  - volume: >= 10k contracts on Kalshi, >= $50k on Polymarket;
  - open >= 7 days (Kalshi; Polymarket's history set is >= 14), so "the day
    after it opened" leaves something to forecast;
  - not a price level (indices, commodities, crypto, rates, FX) and not a
    single sports game: Kalshi's Financials / Crypto / Commodities / Mentions
    categories and a title regex on both venues;
  - a market price exists the day after opening (12-36h on Kalshi, the first
    history point >= 24h on Polymarket). Kalshi markets with no quote then were
    too illiquid to give a benchmark and are dropped.

``close`` is when the OUTCOME BECAME KNOWN -- Kalshi's settlement time,
Polymarket's actual close -- not the scheduled end. Markets often resolve
early ("TikTok banned before May 2025?" closed in January) or late (disputes),
and the split's leak guard is about when a training outcome was knowable.

SERIAL VARIANTS. Polymarket lists many recurring questions as separate events
with no series tag ("Tesla beats quarterly earnings?" every quarter, "Russia
captures X by <month>?"). A market whose question signature
(market_clusters.signature: dates, numbers and filler removed) is shared with
any other market in the set is dropped, every member of the group -- the same
strictness as Kalshi's one-market series. It is also the unit the eval's
held-out guard joins on.

CROSS-VENUE DUPLICATES (configs/market_question_duplicates.json): the same
event listed on both venues, found by title similarity + resolution dates
within 45 days and reviewed by hand. The Kalshi copy is kept.

Steps (each resumable; WORK defaults to ~/.cache/pt-tmp/markets):

    python scripts/market_questions.py kalshi-series
    python scripts/market_questions.py kalshi-unique          # ~2h, 2 requests per series
    python scripts/market_questions.py kalshi-day1
    python scripts/market_questions.py poly-index --history '/data/lab/prob_token/data/polymarket/history-*.jsonl'
    python scripts/market_questions.py poly-meta
    python scripts/market_questions.py merge --out data/market_questions/markets.jsonl

The output feeds ``scripts/make_binary_data.py events``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import collections
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from market_clusters import signature  # noqa: E402
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
GAMMA = "https://gamma-api.polymarket.com"
DUPLICATES = ROOT / "configs" / "market_question_duplicates.json"

KALSHI_MIN_VOLUME = 10_000      # contracts
POLY_MIN_VOLUME = 50_000        # USD
MIN_DAYS_OPEN = 7
KALSHI_DROP_CATEGORIES = {"Financials", "Crypto", "Commodities", "Mentions"}
KALSHI_PRICE = re.compile(
    r"(price|close (above|below|at)|above \$|below \$|S&P|Nasdaq|Dow|bitcoin|ethereum|BTC|ETH|"
    r"gold|oil|WTI|gas prices|treasury|yield|CPI|inflation rate|exchange rate)", re.I)
KALSHI_GAME = re.compile(r"\b(vs\.?|beat|win (game|match)|score|points|touchdowns?|goals?)\b", re.I)
POLY_PRICE = re.compile(
    r"\b(price of|close (above|below|at)|above \$|below \$|reach \$|hit \$|dip to \$|"
    r"\$[0-9][0-9,.]*[kKmM]?\b.*(on|by|in|at)|bitcoin|btc|ethereum|\beth\b|solana|xrp|dogecoin|"
    r"crypto|gold|silver|oil|crude|s&p|nasdaq|dow jones|stock|shares|market cap|fdv|token|"
    r"airdrop|treasury yield|exchange rate|usd/|eur/)\b", re.I)


def _get(url: str, tries: int = 6):
    err = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:  # network hiccups: back off and retry
            err = e
        time.sleep(2 * (i + 1))
    raise err


def _ts(s: str) -> dt.datetime:
    return dt.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc)


def _done(path: pathlib.Path, key: str) -> set:
    return {json.loads(l)[key] for l in open(path)} if path.exists() else set()


# ---------------------------------------------------------------- Kalshi

def kalshi_series(a) -> None:
    out, cur = [], ""
    while True:
        d = _get(f"{KALSHI}/series?limit=1000" + (f"&cursor={cur}" if cur else ""))
        out += d["series"]
        cur = d.get("cursor") or ""
        if not cur:
            break
    (a.work / "kalshi_series.json").write_text(json.dumps(out))
    print(len(out), "series")


def kalshi_unique(a) -> None:
    """For every series: how many markets it has ever had (capped at 4: two
    from the live endpoint, two from the historical one), and the market
    itself when there is exactly one."""
    series = json.loads((a.work / "kalshi_series.json").read_text())
    out = a.work / "kalshi_series_unique.jsonl"
    done = _done(out, "series")
    with open(out, "a") as fh:
        for i, s in enumerate(series):
            t = s["ticker"]
            if t in done:
                continue
            q = urllib.parse.urlencode({"series_ticker": t, "limit": 2})
            seen = {m["ticker"]: m for path in ("markets", "historical/markets")
                    for m in (_get(f"{KALSHI}/{path}?{q}") or {}).get("markets", [])}
            rec = {"series": t, "category": s.get("category"), "title": s.get("title"), "n_seen": len(seen)}
            if len(seen) == 1:
                rec["market"] = next(iter(seen.values()))
            fh.write(json.dumps(rec) + "\n")
            if i % 1000 == 0:
                print(i, t, flush=True)
            time.sleep(0.05)


def _kalshi_volume(m: dict) -> float:
    v = m.get("volume_fp")
    return float(v) if v not in (None, "") else float(m.get("volume") or 0)


def _kalshi_known(m: dict) -> str:
    """When the outcome became known: settlement, else the (actual) close."""
    return (m.get("settlement_ts") or m["close_time"])[:19]


def kalshi_selected(work: pathlib.Path) -> list[dict]:
    keep = []
    for line in open(work / "kalshi_series_unique.jsonl"):
        r = json.loads(line)
        m = r.get("market")
        if r["n_seen"] != 1 or not m or m.get("result") not in ("yes", "no"):
            continue
        if r["category"] in KALSHI_DROP_CATEGORIES or KALSHI_PRICE.search(m["title"]):
            continue
        if r["category"] == "Sports" and KALSHI_GAME.search(m["title"]):
            continue
        if _kalshi_volume(m) < KALSHI_MIN_VOLUME:
            continue
        if (_ts(m["close_time"]) - _ts(m["open_time"])).days < MIN_DAYS_OPEN:
            continue
        keep.append(r)
    return keep


def kalshi_day1(a) -> None:
    """Hourly candles over [open+12h, open+36h]; the one closing nearest
    open+24h with a trade price, else its bid/ask midpoint."""
    out = a.work / "kalshi_day1.jsonl"
    done = _done(out, "ticker")
    with open(out, "a") as fh:
        for i, r in enumerate(kalshi_selected(a.work)):
            m = r["market"]
            if m["ticker"] in done:
                continue
            t0 = int(_ts(m["open_time"]).timestamp())
            q = f"?start_ts={t0 + 12 * 3600}&end_ts={t0 + 36 * 3600}&period_interval=60"
            c = (_get(f"{KALSHI}/historical/markets/{m['ticker']}/candlesticks{q}")
                 or _get(f"{KALSHI}/series/{r['series']}/markets/{m['ticker']}/candlesticks{q}") or {})
            best = None
            for k in c.get("candlesticks") or []:
                p = (k.get("price") or {}).get("close")
                b, s = (k.get("yes_bid") or {}).get("close"), (k.get("yes_ask") or {}).get("close")
                mid = (float(b) + float(s)) / 2 if b is not None and s is not None else None
                if p is None and mid is None:
                    continue
                d = abs(k["end_period_ts"] - (t0 + 86400))
                if best is None or d < best[0]:
                    best = (d, None if p is None else float(p), mid)
            day1 = None if best is None else (best[1] if best[1] is not None else best[2])
            fh.write(json.dumps({
                "venue": "kalshi", "id": m["ticker"], "series": r["series"], "category": r["category"],
                "title": m["title"], "rules": m.get("rules_primary") or "",
                "open": m["open_time"][:19], "close": _kalshi_known(m),
                "outcome": int(m["result"] == "yes"), "day1": day1, "volume": _kalshi_volume(m)}) + "\n")
            if i % 100 == 0:
                print(i, m["ticker"], flush=True)
            time.sleep(0.05)


# ------------------------------------------------------------ Polymarket

def poly_index(a) -> None:
    """One row per market in the belief-updating price-history download
    (already >= $50k volume), with the first price >= 24h into its history."""
    out = a.work / "poly_index.jsonl"
    with open(out, "w") as fh:
        for f in sorted(glob.glob(a.history)):
            for line in open(f):
                r = json.loads(line)
                m, h = r["market"], r["history"]
                day1 = next((x["p"] for x in h if x["t"] >= h[0]["t"] + 86400), None) if h else None
                fh.write(json.dumps({"id": str(m["id"]), "title": m["question"], "open": m["startDate"],
                                     "close": m["endDate"], "volume": m["volumeNum"] or 0,
                                     "day1": day1}) + "\n")


def poly_meta(a) -> None:
    """Gamma metadata for every indexed market: outcome, event, series,
    neg-risk, resolution text."""
    ids = [json.loads(l)["id"] for l in open(a.work / "poly_index.jsonl")]
    out = a.work / "poly_meta.jsonl"
    done = _done(out, "id")
    todo = [i for i in ids if i not in done]
    with open(out, "a") as fh:
        for b in range(0, len(todo), 40):
            for m in _get(f"{GAMMA}/markets?closed=true&limit=100&" + "&".join(f"id={i}" for i in todo[b:b + 40])):
                evs = m.get("events") or []
                fh.write(json.dumps({
                    "id": str(m["id"]), "outcomePrices": m.get("outcomePrices"), "negRisk": m.get("negRisk"),
                    "description": m.get("description"), "closedTime": m.get("closedTime"),
                    "events": [{"id": e.get("id"), "seriesSlug": e.get("seriesSlug"),
                                "series": [s.get("slug") for s in (e.get("series") or [])]} for e in evs]}) + "\n")
            time.sleep(0.1)


def poly_selected(work: pathlib.Path) -> list[dict]:
    meta = {m["id"]: m for m in map(json.loads, open(work / "poly_meta.jsonl"))}
    rows = [json.loads(l) for l in open(work / "poly_index.jsonl")]
    event_size: dict = {}
    for r in rows:
        ev = ((meta.get(r["id"]) or {}).get("events") or [{}])[0].get("id")
        event_size[ev] = event_size.get(ev, 0) + 1
    keep = []
    for r in rows:
        m = meta.get(r["id"])
        if not m or not m.get("outcomePrices"):
            continue
        prices = json.loads(m["outcomePrices"])
        if len(prices) != 2:
            continue
        y = float(prices[0])
        if 0.01 <= y <= 0.99:
            continue  # not cleanly resolved
        ev = (m.get("events") or [{}])[0]
        if ev.get("seriesSlug") or ev.get("series") or m.get("negRisk") or event_size.get(ev.get("id")) != 1:
            continue
        if POLY_PRICE.search(r["title"]) or r["volume"] < POLY_MIN_VOLUME or r["day1"] is None:
            continue
        close = m.get("closedTime") or r["close"]  # actual close first: when the outcome was known
        keep.append({"venue": "polymarket", "id": r["id"], "series": None, "category": None,
                     "title": r["title"], "rules": m.get("description") or "",
                     "open": r["open"][:19].replace(" ", "T"), "close": close[:19].replace(" ", "T"),
                     "outcome": int(y > 0.99), "day1": float(r["day1"]), "volume": float(r["volume"])})
    return keep


# ----------------------------------------------------------------- merge

def merge(a) -> None:
    dup = json.loads(DUPLICATES.read_text())["pairs"]
    drop_poly = {p["polymarket"] for p in dup}
    kalshi = [json.loads(l) for l in open(a.work / "kalshi_day1.jsonl")]
    known = {r["market"]["ticker"]: _kalshi_known(r["market"])
             for r in map(json.loads, open(a.work / "kalshi_series_unique.jsonl")) if r.get("market")}
    for r in kalshi:
        r["close"] = known[r["id"]]
    no_price = [r for r in kalshi if r["day1"] is None]
    kalshi = [r for r in kalshi if r["day1"] is not None]
    poly = poly_selected(a.work)
    kept_poly = [r for r in poly if r["id"] not in drop_poly]
    pool = kalshi + kept_poly
    sig_n = collections.Counter(signature(r["title"]) for r in pool)
    kept = [r for r in pool if sig_n[signature(r["title"])] == 1]
    serial = collections.Counter(r["venue"] for r in pool if sig_n[signature(r["title"])] > 1)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for r in kept:
            fh.write(json.dumps(r) + "\n")
    summary = {"kalshi_no_day1_price": len(no_price),
               "polymarket_cross_venue_duplicates": len(poly) - len(kept_poly),
               "serial_variants_dropped": dict(serial),
               "kalshi": sum(r["venue"] == "kalshi" for r in kept),
               "polymarket": sum(r["venue"] == "polymarket" for r in kept),
               "total": len(kept)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(summary)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=pathlib.Path,
                    default=pathlib.Path(os.path.expanduser("~/.cache/pt-tmp/markets")))
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("kalshi-series", "kalshi-unique", "kalshi-day1", "poly-meta"):
        sub.add_parser(name)
    p = sub.add_parser("poly-index")
    p.add_argument("--history", default="/data/lab/prob_token/data/polymarket/history-*.jsonl")
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    {"kalshi-series": kalshi_series, "kalshi-unique": kalshi_unique, "kalshi-day1": kalshi_day1,
     "poly-index": poly_index, "poly-meta": poly_meta, "merge": merge}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
