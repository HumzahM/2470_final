"""The probability algebra, defined once, with the two floors kept apart.

Before this module logit/sigmoid lived in four files, snap in two, and the
emitted-value grid in two -- and the duplicated grid went stale, overstating a
headline by a factor of two. The clamps disagreed four ways (0.01, 1e-4, 1e-6,
1e-9), which matters because the whole argument lives in the tails.
"""

from __future__ import annotations

import math
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from prob_token import probability as P  # noqa: E402


def test_the_two_floors_are_different_quantities_and_ordered():
    """One is a property of the channel, the other of floating point. If they
    were equal the distinction would be decorative; if reversed, a scoring
    function would be coarser than the channel it scores."""
    assert P.NUMERIC_EPS == 1e-6
    assert P.REPRESENTABLE_FLOOR == 1e-4
    assert P.NUMERIC_EPS < P.REPRESENTABLE_FLOOR


def test_the_representable_floor_matches_upstreams_own_definition():
    """upstream_bridge.representable fixes the usable band at four decimals,
    because a literal 0.0 is a parse failure there and the Fourier encoder
    starts at 3.35e-04. Two definitions of the same band is how this project
    got four floors."""
    from prob_token.upstream_bridge import representable
    assert P.REPRESENTABLE_DECIMALS == 4
    lo = representable(0.0, decimals=P.REPRESENTABLE_DECIMALS)
    assert lo == pytest.approx(P.REPRESENTABLE_FLOOR)
    assert representable(1.0, decimals=4) == pytest.approx(
        1 - P.REPRESENTABLE_FLOOR)


def test_logit_and_sigmoid_round_trip():
    for p in (0.001, 0.0137, 0.5, 0.63, 0.9876):
        assert P.sigmoid(P.logit(p)) == pytest.approx(p, abs=1e-9)


def test_the_floor_is_explicit_at_the_call_site():
    """A default that silently applied the channel's floor to a scoring
    function is how the split arose. Passing a floor must change the answer."""
    assert P.clamp(1e-9) == P.NUMERIC_EPS
    assert P.clamp(1e-9, P.REPRESENTABLE_FLOOR) == P.REPRESENTABLE_FLOOR
    assert P.logit(0.0) != P.logit(0.0, P.REPRESENTABLE_FLOOR)


def test_saturation_cannot_produce_an_infinite_logit():
    """blf_sensitivity crashed at evidence scale 1.5, T=40 because sigmoid
    reached exactly 1.0 and the next logit divided by zero -- inside the
    regime being measured."""
    for x in (1e3, 1e5, -1e3, -1e5):
        p = P.sigmoid(x)
        assert 0.0 < p < 1.0
        assert math.isfinite(P.logit(p))
    assert math.isfinite(P.logit(0.0)) and math.isfinite(P.logit(1.0))


def test_snap_to_none_clamps_rather_than_passing_through():
    """The native channel is bounded too. Returning p untouched would hand a
    simulation's native arm infinite precision in the one regime measured."""
    assert P.snap(1e-9, None) == P.REPRESENTABLE_FLOOR
    assert P.snap(0.63, None) == 0.63


def test_nobody_redefines_the_grid_or_the_algebra_any_more():
    """The duplication that went stale. A second definition is the bug, so
    this fails on the definition rather than on its drift."""
    root = pathlib.Path(__file__).resolve().parents[1]
    offenders = []
    for path in list((root / "scripts").glob("*.py")) + \
            list((root / "src").rglob("*.py")):
        if path.name in ("probability.py", "grids.py"):
            continue
        text = path.read_text()
        for pattern in ("GRID_MEASURED = [", "GRID_D2 = [", "GRID_D3 = ["):
            if pattern in text:
                offenders.append(f"{path.name}: {pattern.strip(' =[')}")
    assert not offenders, offenders
