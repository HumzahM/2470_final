"""The KL reward: the eval metric used as the training objective.

The one thing here that is not arithmetic is
`test_every_reward_kind_beats_the_format_floor`. KL is unbounded and the
unreadable-answer floor is finite, so without a cap a policy is paid to emit
garbage instead of a confidently wrong number -- and that failure would look
like improving format discipline in the logs. The invariant is asserted over
ALL of REWARD_KINDS, not just "kl", so a kind added later cannot reintroduce
it silently.
"""

import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prob_token.market_rewards import (  # noqa: E402
    FORMAT_PENALTY,
    KL_CAP,
    REWARD_KINDS,
    WORST_BRIER,
    market_reward,
)
from prob_token.scoring import kl_bernoulli  # noqa: E402

FLOOR = -WORST_BRIER + FORMAT_PENALTY


def kl(p, q=0.33, p0=0.30):
    return market_reward(p, kind="kl", p_after=q, p_before=p0)


# ── it is the eval metric, exactly ──────────────────────────────────────────

def test_reward_is_the_negated_eval_metric():
    assert kl(0.40) == pytest.approx(-kl_bernoulli(0.33, 0.40))


def test_perfect_prediction_scores_zero():
    assert kl(0.33) == pytest.approx(0.0, abs=1e-12)


def test_closer_is_always_better_below_the_cap():
    seq = [kl(0.33 + d) for d in (0.00, 0.02, 0.05, 0.10, 0.20)]
    assert seq == sorted(seq, reverse=True)


def test_the_optimum_is_the_target_not_the_prior():
    """A proper scoring rule for the price, so p_after wins over p_before."""
    assert kl(0.33) > kl(0.30)


def test_symmetric_in_neither_direction_on_the_odds_scale():
    """The whole point of KL over MAE: a 0.05 miss costs more near the edge.

    This is the user-facing objection that retired MAE -- 0.05 -> 0.06 is not
    the same as 0.95 -> 0.96 -- expressed as a property of the reward.
    """
    near_edge = market_reward(0.10, kind="kl", p_after=0.05, p_before=0.05)
    mid = market_reward(0.50, kind="kl", p_after=0.45, p_before=0.45)
    assert near_edge < mid


# ── the cap, and the floor it protects ──────────────────────────────────────

def test_confident_miss_is_capped():
    assert kl(0.001, q=0.999) == pytest.approx(-KL_CAP)


def test_cap_is_strictly_above_the_format_floor():
    assert -KL_CAP > FLOOR


def test_unreadable_is_worse_than_any_readable_answer():
    worst_readable = min(kl(p, q=0.999) for p in
                         (0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 0.999, 1.0))
    assert market_reward(None, kind="kl", p_after=0.999,
                         p_before=0.3) < worst_readable


def test_out_of_range_probability_is_unreadable_not_capped():
    assert kl(1.6) == FLOOR


@pytest.mark.parametrize("kind", REWARD_KINDS)
def test_every_reward_kind_beats_the_format_floor(kind):
    """No readable answer may score at or below the unreadable floor.

    Swept over a grid of (p_hat, p_after, p_before) corners rather than argued
    from the formula, because the formulas differ per kind and the point is the
    guarantee, not the algebra.
    """
    grid = (0.0, 0.001, 0.05, 0.3, 0.5, 0.7, 0.95, 0.999, 1.0)
    for p in grid:
        for q in grid:
            for p0 in grid:
                r = market_reward(p, kind=kind, p_after=q, p_before=p0,
                                  resolution=1 if q > 0.5 else 0)
                assert r > FLOOR, (
                    f"{kind}: p={p} q={q} p0={p0} scored {r} <= floor {FLOOR}")


# ── behaviour that matters for the run ──────────────────────────────────────

def test_shrinking_an_overshoot_is_rewarded():
    """The gradient the run exists to follow.

    The measured policy overshoots by about 2.4x; halving the update toward
    the realised price must score better, or the reward cannot teach the one
    thing we know is wrong.
    """
    q, p0 = 0.40, 0.30
    raw = p0 + 2.4 * (q - p0)        # the model's overshoot
    shrunk = p0 + 1.0 * (q - p0)     # corrected
    assert kl(shrunk, q=q, p0=p0) > kl(raw, q=q, p0=p0)


def test_echoing_the_prior_is_the_no_signal_floor_not_a_win():
    """Absent signal the prior is near-optimal, but never better than truth."""
    q, p0 = 0.37, 0.30
    assert kl(p0, q=q, p0=p0) < kl(q, q=q, p0=p0)


def test_wrong_direction_costs_more_than_standing_pat():
    q, p0 = 0.40, 0.30
    assert kl(0.20, q=q, p0=p0) < kl(p0, q=q, p0=p0)


def test_kl_needs_p_after():
    with pytest.raises(ValueError, match="p_after"):
        market_reward(0.5, kind="kl")


def test_kl_does_not_need_p_before():
    """It is a function of the prediction and the outcome only.

    So it can score a run whose parquet predates p_before being carried, and
    so the reward cannot accidentally depend on the prior it is meant to be
    judged against.
    """
    assert market_reward(0.5, kind="kl", p_after=0.5) == pytest.approx(0.0)


def test_kl_is_finite_at_both_extremes():
    for p in (0.0, 1.0):
        for q in (0.0, 1.0):
            r = market_reward(p, kind="kl", p_after=q)
            assert math.isfinite(r)
