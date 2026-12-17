"""Resolved binary forecasting questions and the prompts that ask for them.

Two question sets, scored the same way (Brier against the 0/1 outcome) and split
the same way (by resolution date with a purge, :func:`split_of`):

- **Metaculus** (``nikhilchandak/metaculus-binary``, :func:`load_metaculus`):
  the main forecasting experiment. Asked on the question's start date with its
  background and resolution criteria; no market benchmark.
- **Kalshi + Polymarket** markets, one per market series
  (scripts/market_questions.py), each asked the day after it opened; the
  market's own price that day is the benchmark.

What follows describes the market set.

- **Every evaluation question is asked after every model's training cutoff**
  (the earliest forecast date in val/test is the val start, 2025-07-01), so no
  model can simply know the answer.
- **Report every model against two floors**: the constant base-rate forecast
  and the day-1 market price.
- **The prompt is upstream's binary template, byte for byte**
  (:data:`_BINARY_TEMPLATE`). The two arms differ only in its last
  instruction sentence (:func:`arm_prompt`).
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "MarketQuestion",
    "MetaculusQuestion",
    "load_metaculus",
    "format_binary_prompt",
    "load_markets",
    "split_of",
    "arm_prompt",
    "base_rate_floor",
]

#: Verbatim copy of ``format_forecasting_prompt_binary`` from upstream
#: ``examples/data_preprocess/forecasting/prompt_utils.py``. Copied rather than
#: imported because that path is not an installable package, and pinned by
#: ``tests/test_binary_prompt_fidelity.py``, which calls upstream's own
#: function and asserts byte equality. If upstream edits the template the test
#: fails instead of the arms silently diverging.
_BINARY_TEMPLATE = """You will be asked a binary forecasting question. You have to come up with the best estimate for whether the event asked in the question happens or happened. Please provide your reasoning before stating how likely is the event asked in the question to happen (your confidence of it resolving YES).
        
Question Title: {question_title}
{start_date_text}Question Background: {background}
Resolution Criteria: {resolution_criteria}

Think step by step about the information provided, reason about uncertainty and put your final confidence for the event asked in the question to resolve YES in <probability> </probability> tags. The probability should be a number between 0 and 1.

You will be rewarded based on the probability (p) you assign to your answer. Your answer will be evaluated using the BRIER SCORING RULE which is basically - (1 - p)^2 if your answer is correct and (- (p^2)) if your answer is incorrect. For example, if p = 0.6, and the event resolves to NO, then your score will be (- (0.6^2)) = -0.36 whereas if the event resolves to YES, then your score would be - (1 - 0.6)^2 = -0.16. Thus, the range of the score is [-1, 0]. If you output probability more than 0.5, then it is assumed that you think the event will likely resolve to "YES" while if you output probability less than 0.5, then it is assumed that you think the event will likely resolve to "NO". YOU HAVE TO MAXIMIZE YOUR BRIER SCORE.

Your final answer should be the probability that the event asked will resolve to YES and your response SHOULD STRICTLY END with <probability> </probability> tags."""


def format_binary_prompt(
    question_title: str,
    background: str,
    resolution_criteria: str,
    question_start_date: str = "",
) -> str:
    """Upstream's binary prompt, byte-for-byte."""
    start_date_text = (
        f"Question Start Date: {question_start_date}\n" if question_start_date else ""
    )
    return _BINARY_TEMPLATE.format(
        question_title=question_title,
        start_date_text=start_date_text,
        background=background,
        resolution_criteria=resolution_criteria,
    )


#: The span the two arms differ in: upstream's own instruction, and the
#: marker arm's replacement for it. Nothing else in the prompt changes.
BASELINE_BINARY_FORMAT_INSTRUCTION = (
    "put your final confidence for the event asked in the question to resolve "
    "YES in <probability> </probability> tags. The probability should be a "
    "number between 0 and 1."
)
MARKER_BINARY_FORMAT_INSTRUCTION = (
    "put your final confidence for the event asked in the question to resolve "
    "YES in <probability> </probability> tags. Emit the single token <|prob|> "
    "there; its numeric value is read directly from the model."
)


def arm_prompt(prompt: str, arm: str) -> str:
    """The prompt as one arm reads it: the baseline's is upstream's; the
    marker arm's replaces exactly one sentence. Refuses a prompt without that
    sentence rather than let the arms differ in more than the channel."""
    if arm == "baseline":
        return prompt
    if arm != "prob_marker":
        raise ValueError(f"arm must be baseline or prob_marker, got {arm!r}")
    if prompt.count(BASELINE_BINARY_FORMAT_INSTRUCTION) != 1:
        raise ValueError("the binary format sentence is not in this prompt exactly once")
    return prompt.replace(BASELINE_BINARY_FORMAT_INSTRUCTION, MARKER_BINARY_FORMAT_INSTRUCTION)


@dataclass(frozen=True)
class MarketQuestion:
    """One resolved market (scripts/market_questions.py), asked the day after
    it opened."""

    venue: str        # "kalshi" or "polymarket"
    id: str           # the venue's market id (Kalshi ticker, Polymarket id)
    title: str
    rules: str        # the venue's resolution text
    open: str         # ISO timestamp, UTC
    close: str        # ISO timestamp, UTC
    outcome: int      # 0 or 1
    day1: float       # the market's price the day after it opened: the benchmark

    @property
    def forecast_date(self) -> str:
        """The day the question is asked: one day after the market opened, the
        moment the benchmark price is read."""
        return (dt.date.fromisoformat(self.open[:10]) + dt.timedelta(days=1)).isoformat()

    def prompt(self) -> str:
        return format_binary_prompt(self.title, "", self.rules, self.forecast_date)


def load_markets(path: str) -> list[MarketQuestion]:
    """Read scripts/market_questions.py's output. Every row must be resolved,
    priced, and still open on its forecast date; anything else is a bug
    upstream, not a row to skip."""
    out = []
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            q = MarketQuestion(venue=r["venue"], id=str(r["id"]), title=r["title"].strip(),
                               rules=(r["rules"] or "").strip(), open=r["open"], close=r["close"],
                               outcome=int(r["outcome"]), day1=float(r["day1"]))
            if q.outcome not in (0, 1) or not 0.0 <= q.day1 <= 1.0:
                raise ValueError(f"{q.venue} {q.id}: outcome {q.outcome}, day-1 price {q.day1}")
            if q.close[:10] <= q.forecast_date:
                raise ValueError(f"{q.venue} {q.id}: closes {q.close[:10]}, asked {q.forecast_date}")
            out.append(q)
    return out


@dataclass(frozen=True)
class MetaculusQuestion:
    """One resolved Metaculus binary question, asked on its start date with
    its own background. Same interface as :class:`MarketQuestion` (``day1`` is
    None: there is no benchmark price)."""

    id: str           # the question URL
    title: str
    background: str
    rules: str        # the resolution criteria
    open: str         # date_begin
    close: str        # date_resolve_at
    outcome: int
    venue: str = "metaculus"
    day1: float | None = None

    @property
    def forecast_date(self) -> str:
        return self.open[:10]

    def prompt(self) -> str:
        return format_binary_prompt(self.title, self.background, self.rules, self.forecast_date)


def load_metaculus(path: str) -> tuple[list[MetaculusQuestion], dict[str, int]]:
    """The downloaded ``metaculus-binary`` parquet as questions, and drop counts.

    Dropped: unresolved or non-binary rows, rows without resolution criteria
    (the model cannot know what counts as YES), and unparseable dates. Rows
    with byte-identical prompts collapse to one; a group whose copies resolve
    differently (one "Keynesian Groupy Contest" pair) is dropped whole.
    """
    import pyarrow.parquet as pq  # only the data build reads parquet

    counts = {"rows": 0, "unusable": 0, "duplicate_copies": 0, "contradictory": 0}
    groups: dict[str, list[MetaculusQuestion]] = {}
    for r in pq.read_table(path).to_pylist():
        counts["rows"] += 1
        crit = (r.get("resolution_criteria") or "").strip()
        try:
            begin = dt.date.fromisoformat(str(r.get("date_begin") or "")[:10]).isoformat()
            close = dt.date.fromisoformat(str(r.get("date_resolve_at") or "")[:10]).isoformat()
        except ValueError:
            begin = close = ""
        if (not r.get("is_resolved") or r.get("question_type", "binary") != "binary"
                or r.get("resolution") not in (0, 1) or not crit or not begin or not close):
            counts["unusable"] += 1
            continue
        q = MetaculusQuestion(id=str(r.get("url") or ""), title=(r.get("question") or "").strip(),
                              background=(r.get("background") or "").strip(), rules=crit,
                              open=begin, close=close, outcome=int(r["resolution"]))
        groups.setdefault(q.prompt(), []).append(q)
    out = []
    for members in groups.values():
        if len({m.outcome for m in members}) > 1:
            counts["contradictory"] += len(members)
            continue
        counts["duplicate_copies"] += len(members) - 1
        out.append(members[0])
    return out, counts


def split_of(q: MarketQuestion, val_start: str, test_start: str) -> str | None:
    """``train``, ``val``, ``test``, or None (purged).

    By RESOLUTION date: train resolves before ``val_start``, val before
    ``test_start``, test after. And an evaluation question must be ASKED on or
    after ``val_start`` -- after every training outcome is known. Otherwise a
    question asked in August and resolving in December could be scored against
    a model trained on September's outcomes ("appearance by Sep 15" in train,
    "by Oct 15" in test). Those questions are purged, not moved.
    """
    if q.close[:10] < val_start:
        return "train"
    if q.forecast_date < val_start:
        return None
    return "val" if q.close[:10] < test_start else "test"


def base_rate_floor(outcomes: Iterable[int]) -> tuple[float, float]:
    """``(base_rate, best_constant_Brier)``: the no-information forecast and
    its score. Nothing below that margin is evidence of forecasting."""
    vals = list(outcomes)
    if not vals:
        raise ValueError("no questions")
    rate = sum(vals) / len(vals)
    return rate, rate * (1.0 - rate)
