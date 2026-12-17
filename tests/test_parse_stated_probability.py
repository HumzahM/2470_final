"""Reading the marker arm's own belief out of its prose.

The marker arm writes <|prob|> where the baseline writes digits, so
parse_text has nothing to read and dropped 97 of 100 chains on the first
canary. The number it argued to is still in the chain, and that number is
what a self-consistent SFT target needs.

All strings here are shapes measured on real stage-2 completions.
"""

import pytest

from prob_token.scoring import parse_stated_probability as parse


def test_markers_sprayed_mid_prose_do_not_truncate_the_number():
    """The observed failure: the model emits markers inside a sentence."""
    t = ("In conclusion, the best estimate I can give is around 60% "
         "probability. Therefore, the final answer would be "
         "60.3<|prob|><|prob|>.")
    assert parse(t) == pytest.approx(0.60)


def test_a_span_of_nothing_but_markers_and_a_fragment():
    assert parse("<probability><|prob|><|prob|>.6<|prob|><|prob|></probability>") \
        == pytest.approx(0.6)


def test_a_percentage_beats_a_bare_decimal_because_scale_is_explicit():
    """The same chain mixes scales, so an explicit % is the only clear claim.

    Measured: this model wrote "the previous day's 40.315" for a prior
    rendered 0.403 and concluded "around 60% probability".
    """
    t = "the previous day's 40.315 suggests 0.9, but I settle on 60%"
    assert parse(t) == pytest.approx(0.60)


def test_the_last_statement_wins_because_a_chain_revises():
    assert parse("first I thought 0.20, then 0.35, finally 0.44") \
        == pytest.approx(0.44)


def test_a_bare_decimal_is_read_when_no_percentage_is_given():
    assert parse("I estimate 0.42 given the news") == pytest.approx(0.42)


@pytest.mark.parametrize("t", [
    "no number at all here",
    "it is 150% certain",          # out of range
    "the count rose to 42 ships",  # an integer, not a probability
    "",
])
def test_unclear_is_refused_rather_than_guessed(t):
    """A wrong scale is a 100x error in the label; there are spare events."""
    assert parse(t) is None


def test_zero_and_one_are_refused_as_degenerate():
    assert parse("exactly 0% chance") is None
    assert parse("a full 100% certainty") is None


def test_it_does_not_read_the_prior_out_of_the_prompt_shaped_text():
    """A percentage must win over a decimal that happens to appear first."""
    t = "Current estimate: 0.330. After the news I would say 48%."
    assert parse(t) == pytest.approx(0.48)
