"""Reading a probability out of a completion, and scoring a set of them.

These invariants were tested through scripts/eval_belief_arm.py until the
synthetic belief task was retired. The functions outlived that script --
scripts/eval_market_update.py imported them from it -- so they live in
src/prob_token/scoring.py now and are tested here.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prob_token.scoring import (  # noqa: E402
    NORM_LIMIT,
    TOLERANCE,
    is_degenerate,
    parse_text,
    summarise,
)


# --- parsing -----------------------------------------------------------

def test_the_last_probability_wins():
    """A completion that reasons out loud mentions numbers before it answers.
    The ANSWER is the last one inside the tags."""
    assert parse_text(
        "maybe <probability>0.20</probability> no, "
        "<probability>0.70</probability>") == 0.70


def test_an_unparseable_completion_returns_none_rather_than_a_number():
    """Scoring an unreadable answer as 0.0 would make a format failure look
    like a confident wrong answer, which is a different defect."""
    assert parse_text("I cannot say") is None
    assert parse_text("") is None
    assert parse_text(None) is None


def test_a_value_outside_the_unit_interval_is_rejected():
    assert parse_text("<probability>1.4</probability>") is None
    assert parse_text("<probability>-0.2</probability>") is None


def test_a_non_numeric_span_is_skipped_not_fatal():
    assert parse_text(
        "<probability>soon</probability><probability>0.3</probability>"
    ) == 0.3


# --- scoring -----------------------------------------------------------

def test_format_failures_are_counted_not_scored():
    """n is the readable rows; format_fail is the share of ALL rows that were
    not readable. Dropping them from the denominator would hide them."""
    d = summarise([(0.4, 0.5)], 4)
    assert d["n"] == 1
    assert d["format_fail"] == pytest.approx(0.75)


def test_nothing_readable_is_a_total_failure_not_a_crash():
    d = summarise([], 10)
    assert d["n"] == 0 and d["format_fail"] == 1.0


def test_mae_and_mse_are_both_reported():
    """They answer different questions and were conflated once in reporting:
    0.2709 was MAE and got called Brier."""
    d = summarise([(0.0, 1.0), (1.0, 0.0)], 2)
    assert d["mae"] == pytest.approx(1.0)
    assert d["mse"] == pytest.approx(1.0)
    d2 = summarise([(0.5, 0.0)], 1)
    assert d2["mae"] == pytest.approx(0.5)
    assert d2["mse"] == pytest.approx(0.25)


def test_the_coarseness_measures_are_reported():
    """A readout that has collapsed onto round tenths scores well on MAE and
    is useless as a continuous channel, which is the whole claim."""
    d = summarise([(0.1, 0.1), (0.2, 0.2), (0.37, 0.37)], 3)
    assert d["near_tenth"] == pytest.approx(2 / 3)
    assert d["distinct"] == 3
    assert d["two_dp_or_fewer"] == pytest.approx(1.0)


def test_the_tenth_tolerance_is_the_operating_precision():
    """3dp is the stated precision, so a value that rounds to a tenth at 3dp
    is one the readout landed on rather than chose."""
    assert TOLERANCE == 0.0004
    # 0.0006 away: outside. 0.0003 away: inside.
    assert summarise([(0.1006, 0.1)], 1)["near_tenth"] == 0.0
    assert summarise([(0.1003, 0.1)], 1)["near_tenth"] == 1.0


# --- the head guard ----------------------------------------------------

def test_a_missing_proj_weight_is_not_called_diverged():
    """The mlp head variants have no proj.weight, and this check does not
    cover them -- it must not fail them either."""
    assert is_degenerate(None) is False
