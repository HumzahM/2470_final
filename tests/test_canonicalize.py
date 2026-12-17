"""Tests for the Stage-1 probability canonicalizer (brief section 6.0)."""

import math

import pytest

from prob_token.canonicalize import (
    EPS,
    Ambiguity,
    CanonicalizerError,
    Scale,
    canonicalize_value,
    find_probability_spans,
    parse_probability,
    render_probability,
    rewrite_with_text,
    rewrite_with_typed,
)

TOL = 1e-9


# --------------------------------------------------------------------------- #
# The headline requirement: equivalent surface forms collapse to one value
# --------------------------------------------------------------------------- #

EQUIVALENT_TO_0_637 = [
    "0.637",
    ".637",
    "63.7%",
    "63.7 percent",
    "63.7 per cent",
    "63.7pct",
    "63.7 pct.",
    "p = 0.637",
    "probability: 0.637",
    "0.637 probability",
]


@pytest.mark.parametrize("surface", EQUIVALENT_TO_0_637)
def test_equivalent_surface_forms_collapse(surface):
    span = parse_probability(surface)
    assert span is not None, surface
    assert span.value == pytest.approx(0.637, abs=TOL), surface


def test_percent_and_fraction_of_same_digits_are_distinguished():
    """0.637 and 63.7% are the same number; 0.637% is not."""
    assert parse_probability("0.637").value == pytest.approx(0.637, abs=TOL)
    assert parse_probability("63.7%").value == pytest.approx(0.637, abs=TOL)
    assert parse_probability("0.637%").value == pytest.approx(0.00637, abs=TOL)


# --------------------------------------------------------------------------- #
# Scale detection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "surface,value,scale",
    [
        ("0.42", 0.42, Scale.FRACTION),
        ("42%", 0.42, Scale.PERCENT),
        ("1 in 5", 0.2, Scale.ONE_IN_N),
        ("three in five", 0.6, Scale.N_IN_M),
        ("three-in-five", 0.6, Scale.N_IN_M),
        ("1.76:1", 0.6376811594, Scale.ODDS_RATIO),
        ("2 to 1", 2 / 3, Scale.ODDS_RATIO),
    ],
)
def test_scale_detection(surface, value, scale):
    span = parse_probability(surface)
    assert span is not None, surface
    assert span.scale is scale
    assert span.value == pytest.approx(value, abs=1e-8)


def test_compound_forms_beat_bare_number():
    """'1 in 5' must not parse as the bare number 1."""
    span = parse_probability("1 in 5")
    assert span.scale is Scale.ONE_IN_N
    assert span.value == pytest.approx(0.2, abs=TOL)


# --------------------------------------------------------------------------- #
# Ambiguity is reported, never hidden
# --------------------------------------------------------------------------- #


def test_bare_number_above_one_is_flagged_and_read_as_percent():
    span = parse_probability("63")
    assert span.ambiguity is Ambiguity.BARE_GT_ONE
    assert not span.is_certain
    assert span.value == pytest.approx(0.63, abs=TOL)


def test_bare_number_above_one_can_be_left_as_fraction():
    span = parse_probability("63", assume_percent_if_gt_one=False)
    assert span.ambiguity is Ambiguity.BARE_GT_ONE
    # 63 as a fraction is out of range, so it clips to the upper bound.
    assert span.clipped
    assert span.value == pytest.approx(1.0 - EPS, abs=TOL)


@pytest.mark.parametrize("surface", ["0", "1", "1.0"])
def test_boundary_values_are_flagged_ambiguous(surface):
    span = parse_probability(surface)
    assert span.ambiguity is Ambiguity.BARE_BOUNDARY


def test_unambiguous_fraction_is_certain():
    assert parse_probability("0.42").is_certain
    assert parse_probability("42%").is_certain


# --------------------------------------------------------------------------- #
# Clipping: p=0 and p=1 never survive
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("surface", ["0", "0.0", "0%", "0.000"])
def test_zero_is_clipped_away_from_exact_zero(surface):
    span = parse_probability(surface)
    assert span.value == EPS
    assert span.value > 0.0  # the upstream reward treats literal 0.0 as a failure
    assert span.clipped


@pytest.mark.parametrize("surface", ["1", "1.0", "100%"])
def test_one_is_clipped_away_from_exact_one(surface):
    span = parse_probability(surface)
    assert span.value == pytest.approx(1.0 - EPS, abs=TOL)
    assert span.value < 1.0


def test_canonicalize_value_rejects_non_finite():
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(CanonicalizerError):
            canonicalize_value(bad)


def test_strict_mode_raises_on_out_of_range():
    with pytest.raises(CanonicalizerError):
        parse_probability("150%", strict=True)


def test_strict_mode_raises_when_nothing_parses():
    assert parse_probability("no numbers here") is None
    with pytest.raises(CanonicalizerError):
        parse_probability("no numbers here", strict=True)


# --------------------------------------------------------------------------- #
# Span offsets are exact
# --------------------------------------------------------------------------- #


def test_span_offsets_index_the_raw_text():
    text = "The market puts the chance at 63.7% as of today."
    spans = find_probability_spans(text)
    assert len(spans) == 1
    span = spans[0]
    assert text[span.start : span.end] == span.raw
    assert span.raw == "63.7%"
    assert span.value == pytest.approx(0.637, abs=TOL)


# --------------------------------------------------------------------------- #
# Precision: proportions that are not forecast probabilities are left alone
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    [
        "Turnout was 63.7% in the last election.",
        "Inflation fell to 2.4% in March.",
        "The company holds a 30% market share.",
        "Version 0.63 shipped on 2025-04-01.",
    ],
)
def test_untyped_proportions_are_not_detected(text):
    assert find_probability_spans(text) == []


@pytest.mark.parametrize(
    "text,value",
    [
        ("The probability of the event is 0.637.", 0.637),
        ("Forecasters give it a 63.7% chance.", 0.637),
        ("Crowd forecast: 63%", 0.63),
        ("Our confidence is 0.9.", 0.9),
        ("There is roughly a three-in-five chance.", 0.6),
    ],
)
def test_cued_probabilities_are_detected(text, value):
    spans = find_probability_spans(text)
    assert len(spans) == 1, (text, spans)
    assert spans[0].value == pytest.approx(value, abs=1e-8)


def test_multiple_spans_are_returned_in_order():
    text = "Market A chance 0.30, market B chance 0.70."
    spans = find_probability_spans(text)
    assert [round(s.value, 4) for s in spans] == [0.30, 0.70]
    assert spans[0].start < spans[1].start


def test_spans_do_not_overlap():
    text = "chance 63% chance 20%"
    spans = find_probability_spans(text)
    for a, b in zip(spans, spans[1:]):
        assert a.end <= b.start


# --------------------------------------------------------------------------- #
# Matched rewriting: the arms differ only in representation
# --------------------------------------------------------------------------- #


def test_typed_and_text_twins_use_the_same_spans():
    text = "Crowd forecast: 63%. Market odds imply a chance of 0.70."
    typed, spans = rewrite_with_typed(text)
    twin, twin_spans = rewrite_with_text(text, spans)

    assert typed == "Crowd forecast: [PROB=0.6300]. Market odds imply a chance of [PROB=0.7000]."
    assert twin == "Crowd forecast: 0.6300. Market odds imply a chance of 0.7000."
    assert twin_spans == spans
    # Same number of substitutions in both arms.
    assert typed.count("[PROB=") == len(spans)


def test_text_twin_can_render_as_percent():
    text = "Crowd forecast: 63%"
    typed, spans = rewrite_with_typed(text)
    twin, _ = rewrite_with_text(text, spans, as_percent=True)
    assert twin == "Crowd forecast: 63.00%"
    assert typed == "Crowd forecast: [PROB=0.6300]"


def test_rewriting_with_no_spans_is_identity():
    text = "Turnout was 63.7% in the last election."
    typed, spans = rewrite_with_typed(text)
    assert spans == []
    assert typed == text


def test_render_round_trip():
    """text -> scalar -> text is stable to the rendered precision."""
    for value in (0.001, 0.05, 0.25, 0.5, 0.637, 0.9, 0.999):
        rendered = render_probability(value, decimals=4)
        reparsed = parse_probability(rendered)
        assert reparsed is not None
        assert reparsed.value == pytest.approx(value, abs=1e-4)


def test_render_percent_round_trip():
    for value in (0.05, 0.25, 0.637, 0.9):
        rendered = render_probability(value, as_percent=True)
        reparsed = parse_probability(rendered)
        assert reparsed.value == pytest.approx(value, abs=1e-4)
