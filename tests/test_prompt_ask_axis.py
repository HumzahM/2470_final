"""`ask` changes the QUANTITY; `prompt_variant` changes the advice.

Keeping them as two axes is what makes ask x variant a readable 2x2 rather
than one 20-way sweep, and it is what lets "price" stay byte-identical to the
condition every number in notes/ was measured under.

The substantive caution lives in the module docstring of market_prompt, not
here: `event` asks for the model's posterior on the question while the TARGET
is still the market price at t+h. Those are different quantities, so a win
for `event` means the framings agree with the market's revision more -- never
that the forecast is better.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.market_prompt import (  # noqa: E402
    ASK_KINDS,
    ASKS,
    CLAUSES,
    build_prompt,
)


def ev(**kw):
    base = {
        "question": "Will it happen?",
        "description": "Resolves Yes if it happens.",
        "window_start": "2025-11-17T22:30:00Z",
        "window_end": "2025-11-18T04:30:00Z",
        "horizon_hours": 6,
        "p_before": 0.085,
        "p_after": 0.925,
        "selected": [{"ts": "2025-11-17T23:00:00Z", "headline": "A THING",
                      "body": "It happened."}],
    }
    return base | kw


# ------------------------------------------------------------- the default

def test_price_is_the_default():
    assert build_prompt(ev(), 8, 2000) == build_prompt(ev(), 8, 2000,
                                                       ask="price")


def test_the_price_ask_is_byte_identical_to_the_original_sentence():
    """The literal string, because every number in notes/ came through it."""
    q = build_prompt(ev(), 8, 2000, ask="price")
    assert ("Given this news, estimate what the market price was on "
            "2025-11-18 04:30 UTC.") in q


def test_the_event_ask_does_not_mention_a_price():
    q = build_prompt(ev(), 8, 2000, ask="event")
    ask_line = [l for l in q.splitlines() if l.startswith("Given this news")]
    assert len(ask_line) == 1
    assert "price" not in ask_line[0], (
        "the event ask must not ask for a price; that is the other cell"
    )
    assert "resolves Yes" in ask_line[0]


def test_the_event_ask_still_carries_the_timestamp():
    """Without t+h the model does not know which information state it is in,
    and the two asks would differ in more than the quantity."""
    q = build_prompt(ev(), 8, 2000, ask="event")
    assert "2025-11-18 04:30 UTC" in q


def test_the_prior_price_is_still_given_under_both_asks():
    """The ask changes what is RETURNED, not what is known. Dropping the
    price from the event cell would make it a different task, not a
    different framing -- and p_before is the control's whole signal."""
    for ask in ASK_KINDS:
        q = build_prompt(ev(), 8, 2000, ask=ask)
        assert "The market price on 2025-11-17 22:30 UTC was 0.085." in q


# ------------------------------------------------------------- the two axes

def test_an_unknown_ask_is_refused():
    with pytest.raises(ValueError, match="unknown ask"):
        build_prompt(ev(), 8, 2000, ask="vibes")


def test_the_axes_are_independent():
    """All four cells distinct, and each differs from the others in exactly
    the span its axis owns."""
    cells = {(a, v): build_prompt(ev(), 8, 2000, ask=a, variant=v)
             for a in ("price", "event") for v in ("none", "reason_likelihood")}
    assert len(set(cells.values())) == 4
    # the clause span is identical across asks
    d_price = (cells[("price", "reason_likelihood")]
               .replace(cells[("price", "none")].split("Your final answer")[0], ""))
    d_event = (cells[("event", "reason_likelihood")]
               .replace(cells[("event", "none")].split("Your final answer")[0], ""))
    assert d_price == d_event, (
        "the variant must add the same text under either ask, or the 2x2 has "
        "an interaction built into the prompt rather than measured in it"
    )


def test_the_format_sentence_stays_last_under_every_combination():
    """SHOULD STRICTLY END has to be the final instruction the model reads;
    moving it measurably weakens format compliance on an 8B, which would
    confound a calibration result with a parsing one."""
    for a in ASK_KINDS:
        for v in ("none",) + tuple(CLAUSES):
            q = build_prompt(ev(), 8, 2000, ask=a, variant=v)
            assert q.rstrip().endswith("<probability> </probability> tags."), \
                f"ask={a} variant={v}"


# ------------------------------------------------- it reaches the run record

def test_the_reason_clause_asks_for_a_mechanism_not_a_smaller_number():
    """Every other clause is counsel about SIZE. This one must not be, or it
    is a fifteenth damping variant wearing a new name -- and on the gold
    corpus, where every row is a >=0.10 move, damping is the wrong sign."""
    c = CLAUSES["reason_likelihood"].lower()
    for forbidden in ("a little", "small", "only as far", "rarely",
                      "already priced", "a few points"):
        assert forbidden not in c, f"{forbidden!r} makes this a size clause"
    assert "reason" in c


def test_the_eval_records_the_ask_in_its_completions_sidecar():
    """cv_gold_corpus.py reads the sidecar and a sweep writes one per cell;
    a file that cannot name its own prompt is unplaceable once paths move."""
    src = (ROOT / "scripts" / "eval_market_update.py").read_text()
    assert src.count('"ask": a.ask, "prompt_variant": a.prompt_variant,') == 2


def test_both_asks_are_offered_by_the_cli():
    src = (ROOT / "scripts" / "eval_market_update.py").read_text()
    assert 'p.add_argument("--ask", default="price", choices=ASK_KINDS' in src
    assert set(ASKS) == {"price", "event"}
