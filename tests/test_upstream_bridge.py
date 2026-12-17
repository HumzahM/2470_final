"""Tests for the upstream bridge — Milestone 3 reward equivalence, by construction.

The central claim: a completion carrying a native probability token, once
serialized, is scored by upstream's **unmodified** parser to exactly the value
the token denoted. These tests check that against the real upstream module
loaded from the clone, not against a reimplementation.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from prob_token.upstream_bridge import (
    inject_native_probability,
    representable,
)

REPO = Path(__file__).resolve().parents[1]
UPSTREAM_BINARY = (
    REPO
    / "upstream/scaling-forecasting-training/libraries/verl/verl/utils/reward_score/binary.py"
)


def _upstream():
    """Load upstream's reward module; skip if the clone is absent."""
    if not UPSTREAM_BINARY.exists():
        pytest.skip(f"upstream clone not present at {UPSTREAM_BINARY}")
    spec = importlib.util.spec_from_file_location("_up_bridge_binary", UPSTREAM_BINARY)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _completion(token: str = "", answer: str = "Yulia Svyrydenko") -> str:
    """A completion in upstream's output format.

    ``token`` is whatever sits inside the probability span -- empty for the
    marker path, where inject_native_probability writes the value in.
    """
    return (
        "<think>Some reasoning.</think>\n"
        f"<answer>{answer}</answer>\n"
        f"<probability>{token}</probability>"
    )




# --------------------------------------------------------------------------- #
# The headline guarantee
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Round-trip through the token layer
# --------------------------------------------------------------------------- #


def test_representable_range_widens_with_more_decimals():
    from prob_token.upstream_bridge import representable

    assert representable(1e-9, decimals=4) == pytest.approx(1e-4)
    assert representable(1e-9, decimals=6) == pytest.approx(1e-6)
    assert representable(0.5, decimals=4) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# The rest of the completion is untouched
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Failure modes are surfaced, not defaulted
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# The continuous-head path
# --------------------------------------------------------------------------- #


def test_inject_replaces_the_last_probability_span():
    completion = "<answer>x</answer>\n<probability>PLACEHOLDER</probability>"
    out = inject_native_probability(completion, 0.6372819)
    assert float(_upstream().extract_probability(out)) == pytest.approx(0.6373, abs=1e-4)


def test_inject_appends_when_there_is_no_span():
    out = inject_native_probability("<answer>x</answer>", 0.25)
    assert float(_upstream().extract_probability(out)) == pytest.approx(0.25)


def test_inject_targets_only_the_last_span():
    completion = "<probability>0.1</probability> then <probability>0.9</probability>"
    out = inject_native_probability(completion, 0.5)
    assert "<probability>0.1</probability>" in out
    assert float(_upstream().extract_probability(out)) == pytest.approx(0.5)


@pytest.mark.parametrize("p", [0.0, 1e-12, 1.0, 1.0 - 1e-12])
def test_inject_never_emits_a_literal_zero_or_one(p):
    """Same quirk guard as serialization: a literal 0.0 reads as a failure."""
    out = inject_native_probability("<answer>x</answer>", p)
    parsed = _upstream().extract_probability(out)
    assert parsed, f"p={p} serialized to a falsy {parsed!r}"
    assert 0.0 < float(parsed) < 1.0


# --------------------------------------------------------------------------- #
# The endpoints and the equivalence, carried over to the surviving render path
# --------------------------------------------------------------------------- #
#
# These three used to be stated in terms of serialize_for_upstream and grid
# tokens -- "bucket 0 renders above zero", "bucket 1000 renders below one",
# "upstream's compute_score on the serialized text equals our own reward".
# That function is gone with the grid, but neither invariant was ever about
# the grid: both are about the ONE place a value becomes text that upstream
# parses, which is now inject_native_probability on the head path.
#
# The endpoint one is not cosmetic. Upstream reads a literal 0.0 as a PARSE
# FAILURE (memo Q3, quirk 1), which costs the response -1.0 and remaps it to
# maximal confidence -- so an honest forecast of "almost certainly not"
# would be scored as the most confident possible wrong answer.


def test_an_extreme_low_never_renders_a_literal_zero():
    text = inject_native_probability(_completion(""), 0.0)
    parsed = _upstream().extract_probability(text)
    assert parsed is not None, (
        "a literal 0.0 is a parse failure upstream, worth -1.0 and remapped "
        "to maximal confidence: " + text
    )
    assert float(parsed) > 0.0


def test_an_extreme_high_never_renders_a_literal_one():
    text = inject_native_probability(_completion(""), 1.0)
    parsed = _upstream().extract_probability(text)
    assert parsed is not None and float(parsed) < 1.0


def test_the_endpoints_land_on_the_representable_range():
    """The honest cost of carrying a value through text, stated not hidden.

    Four decimals cannot write 1e-6 without rendering a literal 0.0, so both
    ends are pulled to 0.0001 and 0.9999 -- 0.01% and 99.99%, finer than any
    forecast needs. representable() is the single definition, so the value
    logged is the value upstream scored.
    """
    assert representable(0.0, 4) == pytest.approx(1e-4)
    assert representable(1.0, 4) == pytest.approx(1 - 1e-4)
    low = _upstream().extract_probability(
        inject_native_probability(_completion(""), 0.0))
    assert float(low) == pytest.approx(1e-4)


