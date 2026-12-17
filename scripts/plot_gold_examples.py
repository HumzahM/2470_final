#!/usr/bin/env python3
"""Figure: three gold-set events -- a clean jump, an overreaction, a gradual adjustment.

Reads the gold corpus and the 10-minute Polymarket prices; draws, per event,
12 h before to 8 h after the trigger, the trigger time, and p_before / p_after
(the 6-hour target). Also classifies EVERY gold event the same way and prints
the shares for the caption:

  overreaction  the price overshoots p_after, at any point in the 6 h window,
                by >= 25% of the eventual move
  clean         otherwise, >= 75% of the move is done 1 h after the news
  gradual       the rest

Writes notes/figures/gold_examples.{pdf,png}. Style: scripts/plot_style.py.
"""
import datetime as dt
import json
import pathlib
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_style import COMPACT_RC_PARAMS, WIDTH_FULL, apply_style, save_figure  # noqa: E402

LAB = pathlib.Path("/data/lab/prob_token")
GOLD = LAB / "news_match/gold_h6_obvious_v5.jsonl"
PRICES = LAB / "data/polymarket/fine"
OUT = pathlib.Path(__file__).resolve().parents[1] / "notes/figures/gold_examples"
EVENTS = {   # event_id -> (panel kind, the trigger headline shortened for print)
    "c3751681216@2025-09-24T19:10:02Z@6": ("(a) Clean jump",
        "Officials making arrangements for Trump to visit Japan next month"),
    "c6075501503@2025-03-02T15:30:05Z@6": ("(b) Overreaction",
        "Trump: executive order on digital assets directed crypto strategic reserve that included XRP"),
    "c9000218117@2025-05-04T18:00:05Z@6": ("(c) Gradual adjustment",
        "Romanian hard-right candidate Simion seen in first place in first round – exit poll"),
}
OVERSHOOT, CLEAN_AT_1H = 0.25, 0.75


def ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def prices(r):
    return sorted(json.load(open(PRICES / f"{r['market_id']}.json")))


def price_at(P, t):
    v = None
    for a, p in P:
        if a > t:
            break
        v = p
    return v


def classify(r) -> str:
    P, t0 = prices(r), ts(r["trigger_ts"])
    pb, pa = r["p_before"], r["p_after"]
    d = pa - pb
    s = 1 if d > 0 else -1
    peak = max(s * (p - pa) for t, p in P if t0 <= t <= t0 + 6 * 3600) / abs(d)
    if peak >= OVERSHOOT:
        return "overreaction"
    return "clean" if (price_at(P, t0 + 3600) - pb) / d >= CLEAN_AT_1H else "gradual"


rows = {json.loads(l)["event_id"]: json.loads(l) for l in open(GOLD)}
kinds = [classify(r) for r in rows.values()]
for k in ("clean", "overreaction", "gradual"):
    print(f"{k:13s} {kinds.count(k):4d} / {len(kinds)}  ({100 * kinds.count(k) / len(kinds):.0f}%)")
for eid, (label, _) in EVENTS.items():
    print(f"  panel {label}: classified {classify(rows[eid])}")

apply_style(extra=COMPACT_RC_PARAMS)
fig, axes = plt.subplots(1, 3, figsize=(WIDTH_FULL, 3.0), sharey=True)
for ax, (eid, (label, headline)) in zip(axes, EVENTS.items()):
    r = rows[eid]
    t0 = ts(r["trigger_ts"])
    pts = [((t - t0) / 3600, p) for t, p in prices(r) if -12 * 3600 <= t - t0 <= 8 * 3600]
    x, y = zip(*pts)
    ax.axvspan(0, 6, color="0.92", lw=0)
    ax.plot(x, y, color="tab:blue", lw=1.5, drawstyle="steps-post")
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.plot([0, 6], [r["p_before"], r["p_after"]], "o", ms=4, color="tab:blue", zorder=5)
    ax.text(-0.5, r["p_before"] + 0.04, f"{r['p_before']:.2f}", ha="right", va="bottom")
    hi = r["p_after"] > 0.9
    ax.text(6, r["p_after"] + (-0.06 if hi else 0.05), f"{r['p_after']:.2f}", ha="center",
            va="top" if hi else "bottom")
    ax.annotate("News", xy=(0, 0.97), xytext=(-6, 0.97), va="center", ha="center",
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    ax.text(0.5, -0.2, textwrap.fill("“" + headline + "”", 40), transform=ax.transAxes,
            ha="center", va="top", style="italic", color="0.3", fontsize=7)
    ax.set_title(label + "\n" + textwrap.fill(r["question"], 30), fontsize=8)
    ax.set_xlim(-12, 8)
    ax.set_xticks([-12, -6, 0, 6])
    ax.set_xticklabels(["−12h", "−6h", "0", "+6h"])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0.0", "0.5", "1.0"])
axes[0].set_ylabel("Market price")
fig.tight_layout()
print("wrote", *save_figure(fig, OUT))
