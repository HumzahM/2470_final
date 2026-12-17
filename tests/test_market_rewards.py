"""Four rewards, each a proper score for a different quantity.

Measured over the 44,352 training events, which is why there is more than
one:

    copy the prior (p_hat = p0)                     MSE 0.01763
    oracle DIRECTION, constant magnitude E|m|       MSE 0.01273   +0.00491
    oracle MAGNITUDE, direction at the measured 57% MSE 0.03055   -0.01292
    oracle direction AND magnitude                  MSE 0.00000   +0.01763

72% of the headroom is magnitude. Magnitude skill is worthless below 75%
direction accuracy, because a correctly sized move in the wrong direction
costs 4x the same move in the right one -- and measured direction accuracy is
56.9%, falling to 50.3% (chance) on moves above 0.20. So scoring the signed
error spends the gradient on a quantity the news does not carry.
"""

from __future__ import annotations

import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prob_token.market_rewards import (  # noqa: E402
    DEFAULT_KIND,
    DIRECTION_KAPPA,
    FORMAT_PENALTY,
    REWARD_KINDS,
    WORST_BRIER,
    market_reward,
)

P0, Q = 0.33, 0.43          # realised move of +0.10


def R(p, kind, **kw):
    return market_reward(p, kind=kind, p_after=Q, p_before=P0, **kw)


# --- the control stays the control -------------------------------------

def test_the_default_is_upstreams_own_rule():
    """Every number measured before this module existed used it, so an unset
    field must reproduce them exactly."""
    assert DEFAULT_KIND == "bernoulli"
    # upstream: (1-p)^2 if resolution==1 else p^2
    assert R(0.3, "bernoulli", resolution=1) == pytest.approx(-(0.7 ** 2))
    assert R(0.3, "bernoulli", resolution=0) == pytest.approx(-(0.3 ** 2))


# --- each is proper for the quantity it names --------------------------

def test_continuous_is_minimised_at_p_after():
    best = max((R(i / 1000, "continuous"), i / 1000) for i in range(1, 1000))
    assert best[1] == pytest.approx(Q, abs=2e-3)


def test_magnitude_is_minimised_at_the_right_move_SIZE():
    rewards = [(R(i / 1000, "magnitude"), i / 1000) for i in range(1, 1000)]
    best = max(rewards)[0]
    # both p0 + |move| and p0 - |move| are optimal: the sign is free
    assert R(P0 + 0.10, "magnitude") == pytest.approx(best, abs=1e-9)
    assert R(P0 - 0.10, "magnitude") == pytest.approx(best, abs=1e-9)


def test_direction_is_proper_for_P_up():
    """With true P(up) = a, expected reward is maximised at implied u = a.
    That is what keeps it from decalibrating to the extremes, which is how
    sign(p-p0)(p1-p0) and (p-p0)(p1-p0) fail."""
    a = 0.6
    best, arg = -9.0, None
    for i in range(1, 2000):
        p = P0 - 0.5 + i * 0.0005
        u = 1 / (1 + math.exp(-DIRECTION_KAPPA * (p - P0)))
        e = -(a * (u - 1) ** 2 + (1 - a) * u ** 2)
        if e > best:
            best, arg = e, u
    assert arg == pytest.approx(a, abs=0.01)
    assert best == pytest.approx(-a * (1 - a), abs=1e-3)


# --- the defining property of each ------------------------------------

def test_magnitude_ignores_the_sign_and_the_others_do_not():
    """The whole point: a wrong sign costs nothing, so the 75% direction
    threshold disappears and no capacity goes to a 57%-predictable
    quantity."""
    right_size_wrong_sign = P0 - 0.10
    assert R(right_size_wrong_sign, "magnitude") == pytest.approx(0.0, abs=1e-9)
    assert R(right_size_wrong_sign, "continuous") < -0.03
    assert R(right_size_wrong_sign, "direction") < -0.4


def test_direction_saturates_so_overshooting_the_size_is_free():
    """Past about 0.3 of move the sigmoid flattens: getting the direction
    right and the size wildly wrong is nearly a full score, where continuous
    still charges for it."""
    near = R(P0 + 0.30, "direction")
    far = R(P0 + 0.50, "direction")
    assert abs(far - near) < 0.04
    # continuous, by contrast, punishes the overshoot hard
    assert R(P0 + 0.50, "continuous") < R(P0 + 0.30, "continuous") - 0.1


def test_copying_the_prior_is_suboptimal_under_every_variant():
    """The attractor this sweep exists to remove. Under upstream's rule
    copying the prior is near-optimal, because p_after ~ p_before plus noise
    the model cannot predict."""
    for kind in REWARD_KINDS:
        kw = {"resolution": 1} if kind == "bernoulli" else {}
        assert R(P0, kind, **kw) < R(Q, kind, **kw), kind


# --- the format term is identical across variants ---------------------

@pytest.mark.parametrize("kind", REWARD_KINDS)
def test_silence_costs_the_same_everywhere(kind):
    """The arms must differ in what a READABLE answer earns, never in what
    silence costs -- or a variant could win by making the marker easier to
    emit rather than the forecast better. Upstream charges -1.25."""
    kw = {"resolution": 1} if kind == "bernoulli" else {}
    assert R(None, kind, **kw) == pytest.approx(-WORST_BRIER + FORMAT_PENALTY)
    assert R(None, kind, **kw) == pytest.approx(-1.25)


@pytest.mark.parametrize("kind", REWARD_KINDS)
def test_an_out_of_range_probability_is_a_format_failure(kind):
    kw = {"resolution": 1} if kind == "bernoulli" else {}
    assert R(1.5, kind, **kw) == pytest.approx(-1.25)
    assert R(-0.5, kind, **kw) == pytest.approx(-1.25)


@pytest.mark.parametrize("kind", REWARD_KINDS)
def test_the_worst_readable_answer_beats_silence(kind):
    """Otherwise the policy would prefer emitting nothing to being wrong,
    which is the opposite of the incentive wanted."""
    kw = {"resolution": 1} if kind == "bernoulli" else {}
    worst = min(R(i / 100, kind, **kw) for i in range(0, 101))
    assert worst > R(None, kind, **kw), kind


# --- refusals ---------------------------------------------------------

def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown reward kind"):
        market_reward(0.5, kind="excess", p_after=Q, p_before=P0)


def test_each_kind_states_what_it_needs():
    with pytest.raises(ValueError, match="resolution"):
        market_reward(0.5, kind="bernoulli")
    with pytest.raises(ValueError, match="p_after"):
        market_reward(0.5, kind="continuous")
    with pytest.raises(ValueError, match="p_before"):
        market_reward(0.5, kind="magnitude", p_after=Q)


# --- what is deliberately absent --------------------------------------

def test_no_excess_return_variant_exists():
    """It would be a no-op. Within a GRPO group every rollout shares the row,
    so p0 and the outcome are constant and the group-mean advantage cancels
    any p_hat-independent term EXACTLY. The baseline belongs in the reported
    metric, never in the reward."""
    assert not any("excess" in k or "skill" in k for k in REWARD_KINDS)
    doc = " ".join(
        __import__("prob_token.market_rewards", fromlist=["x"]).__doc__.split()
    )
    assert "no-op" in doc and "cancels" in doc


def test_the_group_mean_really_does_cancel_an_additive_baseline():
    """Measured rather than asserted, because it is the reason a whole family
    of intuitive rewards is missing."""
    import random
    rng = random.Random(0)
    phat = [rng.uniform(0.05, 0.95) for _ in range(8)]
    plain = [R(p, "continuous") for p in phat]
    excess = [R(p, "continuous") + (P0 - Q) ** 2 for p in phat]

    def adv(rs):
        m = sum(rs) / len(rs)
        return [x - m for x in rs]

    assert all(abs(a - b) < 1e-12 for a, b in zip(adv(plain), adv(excess)))


def test_no_improper_directional_variant_exists():
    """(p-p0)(p1-p0) and sign(p-p0)(p1-p0) are monotone in p, so the optimum
    is unbounded and the policy decalibrates to the extremes."""
    doc = " ".join(
        __import__("prob_token.market_rewards", fromlist=["x"]).__doc__.split()
    )
    assert "monotone" in doc and "decalibrates" in doc


# --- the run chooses, not the parquet ---------------------------------

def test_the_reward_is_selected_at_submit_time():
    """One built dataset serves all four variants, which is what keeps the
    arms on identical events. Rebuilding 44,352 prompts per reward would be
    four chances for them to drift apart."""
    import os
    from prob_token.market_rewards import ENV_VAR, reward_kind_from_env
    assert ENV_VAR == "PROB_REWARD_KIND"
    old = os.environ.get(ENV_VAR)
    try:
        os.environ.pop(ENV_VAR, None)
        assert reward_kind_from_env() is None
        os.environ[ENV_VAR] = "  magnitude  "
        assert reward_kind_from_env() == "magnitude"
        os.environ[ENV_VAR] = ""
        assert reward_kind_from_env() is None, "empty must mean upstream's rule"
    finally:
        if old is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = old


def test_rl_rows_does_not_pin_a_kind_by_default():
    """A pinned row would override the env and silently fix the reward for a
    whole sweep."""
    sys.path.insert(0, str(ROOT / "src"))
    from data.market_sft import rl_rows
    ev = {"event_id": "e", "cluster_id": "c", "market_id": "m",
          "question": "Q?", "description": "D",
          "window_start": "2025-06-01T00:00:00Z",
          "window_end": "2025-06-04T00:00:00Z", "horizon_hours": 72,
          "p_before": 0.33, "p_after": 0.43,
          "selected": [{"ts": "2025-06-02T00:00:00Z", "headline": "H",
                        "body": ""}]}
    xi = rl_rows([ev], "baseline", repeats=1)[0]["extra_info"]
    assert "reward_kind" not in xi
    # every variant's inputs ride along regardless
    assert xi["p_after"] == 0.43 and xi["p_before"] == 0.33
    assert xi["resolution"] in (0, 1)
    # and a pin is honoured when asked for
    pinned = rl_rows([ev], "baseline", repeats=1,
                     reward_kind="magnitude")[0]["extra_info"]
    assert pinned["reward_kind"] == "magnitude"


def test_an_absent_selection_reproduces_upstream_exactly():
    """Every number measured before this sweep used upstream's rule, so the
    unset case has to be bit-identical or the control moves."""
    import importlib.util
    import os
    f = (ROOT / "upstream/scaling-forecasting-training/libraries/verl/verl/"
         "utils/reward_score/binary.py")
    if not f.exists():
        pytest.skip("upstream not present")
    old = os.environ.pop("PROB_REWARD_KIND", None)
    try:
        spec = importlib.util.spec_from_file_location("bp_t", f)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        got = m.compute_score("<probability>0.23</probability>", "YES",
                              {"resolution": 1, "p_after": 0.43,
                               "p_before": 0.33})
        assert got == pytest.approx(-(1 - 0.23) ** 2)
    finally:
        if old is not None:
            os.environ["PROB_REWARD_KIND"] = old


# --- gated_mag: direction gates the magnitude credit -------------------
#
# The shape the task actually has: direction is the prerequisite and decides
# whether the magnitude estimate is worth anything. Reference ladder, measured
# over the 44,352 training events:
#
#   copy the prior                              0.0000
#   random direction, median magnitude          0.2057
#   oracle magnitude, direction at 57%          0.3939
#   best CONSTANT magnitude, oracle direction   0.4212   <- the bar to beat
#   oracle direction AND magnitude              0.7182
#
# 71.8% of events clear the gate, which is why the ceiling is 0.718 and not 1.


def test_a_wrong_direction_scores_exactly_zero():
    right_size_wrong_way = P0 - 0.10
    assert R(right_size_wrong_way, "gated_mag") == 0.0


def test_copying_the_prior_scores_the_floor():
    """The property no Brier variant has. Under upstream's rule copying is
    near-optimal, because p_after ~ p_before plus noise the model cannot
    predict; here it has no direction at all and gates to zero."""
    assert R(P0, "gated_mag") == 0.0
    assert R(Q, "gated_mag") > 0.9


def test_the_credit_rises_to_one_as_the_size_approaches():
    perfect = R(Q, "gated_mag")
    half = R(P0 + 0.05, "gated_mag")
    double = R(P0 + 0.20, "gated_mag")
    assert perfect == pytest.approx(1.0, abs=1e-6)
    assert 0.3 < half < 0.45
    assert double < 0.05
    assert perfect > half > double


def test_a_flat_event_gives_no_signal_rather_than_noise():
    """28.2% of events move under 0.01 and their direction is a coin flip --
    the judge's label agrees 54.0% of the time in that band. Below GATE_EPS
    every rollout scores 0, so the group advantage is identically zero and the
    event teaches nothing. The reward self-selects onto events that have a
    direction, with no filtering of the dataset and so no selection on the
    outcome."""
    from prob_token.market_rewards import GATE_EPS
    flat = P0 + GATE_EPS / 2
    for phat in (P0, P0 + 0.005, P0 - 0.005, P0 + 0.30, 0.95):
        assert market_reward(phat, kind="gated_mag",
                             p_after=flat, p_before=P0) == 0.0


def test_the_kernel_is_gaussian_so_a_wild_overshoot_still_has_gradient():
    """A tent is zero beyond its width, which makes a right-direction wild
    overshoot indistinguishable from a WRONG direction and leaves it no slope
    to improve on. The Gaussian is always positive and always sloped."""
    far = R(P0 + 0.60, "gated_mag")
    farther = R(P0 + 0.65, "gated_mag")
    assert far > 0.0, "a correct direction must never score exactly zero"
    assert far > farther, "and must still be improvable"


def test_the_gate_is_not_symmetric_with_the_magnitude_term():
    """Getting the direction wrong is unrecoverable; getting the size wrong is
    merely expensive. That asymmetry IS the design."""
    wrong_way_perfect_size = R(P0 - 0.10, "gated_mag")
    right_way_bad_size = R(P0 + 0.40, "gated_mag")
    assert wrong_way_perfect_size == 0.0
    assert right_way_bad_size > 0.0


def test_it_is_not_claimed_to_be_proper():
    """The trade is stated, because a reward whose optimum is not the
    conditional mean must not be read as a calibrated forecast. Its optimum
    is the typical move size among CORRECTLY SIGNED events -- a selected
    subpopulation -- which is why the best constant came out at 0.035, nearer
    the 0.027 median than the 0.070 mean."""
    import prob_token.market_rewards as mr
    doc = " ".join(mr.__doc__.split()) + " " + " ".join(
        str(mr.REWARD_KINDS))
    src = pathlib.Path(mr.__file__).read_text()
    assert "NOT A PROPER SCORING RULE" in src.upper()
    assert "selected subpopulation" in src


def test_the_reward_is_bounded_and_silence_is_still_worse():
    """It is non-negative, unlike the Brier variants, so raw values are not
    comparable ACROSS rewards -- only arms within one. What must hold is that
    a readable answer always beats silence."""
    vals = [R(i / 100, "gated_mag") for i in range(101)]
    assert min(vals) >= 0.0 and max(vals) <= 1.0
    assert R(None, "gated_mag") == pytest.approx(-1.25)
    assert min(vals) > R(None, "gated_mag")


# --- the preflight checks the SELECTED reward --------------------------

@pytest.mark.parametrize("kind", REWARD_KINDS)
def test_every_variant_satisfies_what_the_preflight_asserts(kind):
    """p_after beats p_before beats silence. Checked here for all five so a
    new variant fails in the suite rather than in an allocation."""
    row = dict(resolution=1, p_after=0.43, p_before=0.33)
    at_truth = market_reward(0.43, kind=kind, **row)
    at_prior = market_reward(0.33, kind=kind, **row)
    silence = market_reward(None, kind=kind, **row)
    assert at_truth > at_prior, f"{kind} rewards not moving"
    assert min(at_truth, at_prior) > silence, f"{kind} prefers silence"
