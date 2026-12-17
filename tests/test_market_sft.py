"""Training and evaluating on the REAL belief-updating set.

The synthetic belief task is retired. It existed because the only RL
available was binary forecasting, whose prompts carry no probability at all,
so an arm whose distinguishing feature is how it READS a probability had
nothing to read. The price was that it measured Bayesian arithmetic instead
of belief updating.

The real set now exists: 92,428 events at h72, split by time AND cluster into
44,352 earlier training events and 23,107 later held-out ones. Every prompt
carries the market price before the article.

WHY REAL-DATA SFT TEACHES THE CHANNEL AT LEAST AS WELL. In the tied
condition the digits behind <|prob_in|> are BLANKED, so the only path to the
prior is the injected vector -- and on real market data "repeat the prior" is
close to optimal, since the do-nothing Brier is 0.01763 against a 0.1328 RMS
move. Most of the achievable reward IS recovering the injected number, which
makes this a purer channel signal than arithmetic was.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data import market_sft as ms  # noqa: E402


def event(eid="c1@t@72", cluster="c1", p0=0.33, p1=0.42,
          ts="2025-06-01T00:00:00Z", n_news=2):
    return {
        "event_id": eid, "cluster_id": cluster, "market_id": "m1",
        "question": "Q?", "description": "D" * 50,
        "window_start": ts, "window_end": "2025-06-04T00:00:00Z",
        "horizon_hours": 72, "p_before": p0, "p_after": p1,
        "selected": [{"ts": f"2025-06-0{i+1}T00:00:00Z",
                      "headline": f"H{i}", "body": "B" * 100}
                     for i in range(n_news)],
    }


# --- the target --------------------------------------------------------

def test_the_target_is_p_after_quantised_once():
    """Quantised in ONE place and before rendering, so neither arm can be
    trained toward a finer target than the other -- the circularity that
    would let the native channel win on label quality rather than on what it
    does at inference."""
    e = event(p1=0.4237)
    assert ms.target_of(e) == 0.424
    assert ms.render_completion(e, "baseline") == \
        "<probability>0.424</probability>"


def test_the_target_is_clamped_away_from_zero_and_one():
    """logit(0) is infinite and the tied channel encodes
    z = (logit(p) - b) * w / ||w||^2, so a resolved market would inject a
    NaN. p0 is filtered to an unsaturated band when the event is built;
    p_after is NOT, because filtering on it conditions on the outcome."""
    assert ms.target_of(event(p1=0.0)) == 0.001
    assert ms.target_of(event(p1=1.0)) == 0.999
    assert 0 < ms.target_of(event(p1=0.0)) < 1


def test_both_arms_get_the_identical_target():
    e = event(p1=0.4237)
    m = ms.matched_example(e)
    assert "0.424" in m["baseline_completion"]
    assert m["target"] == 0.424
    # the marker arm emits the MARKER; its value is supervised via the head
    assert m["prob_marker_completion"] == \
        "<probability><|prob|></probability>"


# --- the channel -------------------------------------------------------

def test_the_tied_prompt_carries_the_input_marker():
    e = event()
    assert "<|prob_in|>0.330" in ms.render_prompt(e, "prob_marker",
                                                  prior="tied")
    assert "<|prob_in|>" not in ms.render_prompt(e, "prob_marker",
                                                 prior="text")


def test_both_channels_spend_the_same_characters_on_the_number():
    """The marker is the only addition, so prompt length is matched rather
    than confounded."""
    e = event()
    a = ms.render_prompt(e, "prob_marker", prior="text")
    b = ms.render_prompt(e, "prob_marker", prior="tied")
    assert len(b) - len(a) == len("<|prob_in|>")


def test_there_is_no_none_channel():
    """On the synthetic task "none" was kept as an identifiability FLOOR,
    because a prompt with no prior bounds what any readout could do. A real
    market event without its price is not a floor, it is a different and
    harder task."""
    # The point, stated directly: the exact-tuple assertion this used to make
    # failed when "fitted" was added, which is a channel being added and not a
    # floor coming back.
    assert "none" not in ms.PRIOR_CHANNELS
    with pytest.raises(ValueError):
        ms.render_prompt(event(), "prob_marker", prior="none")
    # Still pinned, so a new channel is a deliberate edit here rather than a
    # silent one: "tied" and "fitted" are both native, "text" is not.
    assert ms.PRIOR_CHANNELS == ("text", "tied", "fitted")


def test_the_prompt_is_the_one_the_eval_uses():
    """Not a tidiness point: the arm comparison is measured through this
    prompt, and two copies kept in agreement by hand would fail as an arm
    effect."""
    import eval_market_update as emu
    e = event()
    assert ms.render_prompt(e, "prob_marker", prior="tied") == \
        emu.build_prompt(e, ms.MAX_NEWS, ms.BODY_CHARS, "prob_marker",
                         ms.MARKER_IN)


# --- the RL rows -------------------------------------------------------

def test_the_outcome_is_drawn_not_the_continuous_price():
    """Upstream's scorer is `if resolution == 1: (1-p)**2 else: p**2`, so a
    continuous 0.295 takes the else branch and is scored as p**2 -- pushing
    predictions toward ZERO. Inverted, not approximate."""
    rows = ms.rl_rows([event(p1=0.42)], "prob_marker", repeats=20, seed=1)
    ys = [r["extra_info"]["resolution"] for r in rows]
    assert set(ys) <= {0, 1}
    assert all(r["reward_model"]["ground_truth"] in ("YES", "NO")
               for r in rows)
    # and it is drawn from p_after, so with 20 draws at q=0.42 both appear
    assert 0 < sum(ys) < 20


def test_the_draws_are_seeded_per_event_so_arms_match():
    """Arm A's copy k of event i and arm B's copy k must carry the SAME
    outcome, or the arms are compared on different labels and the difference
    is about the data -- invisible, because both label sets are valid."""
    evs = [event(eid=f"e{i}", p1=0.3 + i / 50) for i in range(10)]
    a = ms.rl_rows(evs, "baseline", repeats=4, seed=7)
    b = ms.rl_rows(evs, "prob_marker", prior="tied", repeats=4, seed=7)
    assert [r["extra_info"]["resolution"] for r in a] == \
           [r["extra_info"]["resolution"] for r in b]
    # different prompts, same labels
    assert a[0]["prompt"] != b[0]["prompt"]


def test_p_after_is_carried_for_the_analysis():
    """A 0/1 outcome does not say what the row was asking, and p_before is
    what "do nothing" would have scored."""
    r = ms.rl_rows([event(p0=0.33, p1=0.42)], "baseline", repeats=1)[0]
    assert r["extra_info"]["p_after"] == 0.42
    assert r["extra_info"]["p_before"] == 0.33
    assert r["extra_info"]["cluster_id"] == "c1"


def test_the_data_source_reaches_the_binary_scorer():
    """Upstream's dispatch and this project's head-target derivation both key
    on "binary", so these rows need no new branch in either."""
    assert "binary" in ms.DATA_SOURCE
    assert ms.DATA_SOURCE == "binary/market"


def test_repeats_must_be_positive():
    with pytest.raises(ValueError):
        ms.rl_rows([event()], "baseline", repeats=0)


def test_irreducible_is_the_floor_a_perfect_model_scores():
    """E[(p-y)^2] = (p-q)^2 + q(1-q), so a perfect model scores q(1-q). Read
    without it, a correct model looks broken."""
    e = event(p1=0.5)
    assert ms.irreducible([e]) == pytest.approx(0.25)
    e2 = event(p1=0.1)
    assert ms.irreducible([e2]) == pytest.approx(0.09)


# --- the split guards --------------------------------------------------

# --- what the hooks and fitters need ----------------------------------

def test_the_injected_values_are_carried_in_prompt_order():
    """The hook injects POSITIONALLY, so a mismatch between the count of
    markers and the count of values misaligns silently."""
    e = event(p0=0.33)
    m = ms.matched_example(e, prior="tied")
    assert m["prob_inputs"] == [0.33]
    assert m["prob_marker_prompt"].count(ms.MARKER_IN) == 1


def test_the_text_channel_carries_no_marker_and_no_mismatch():
    """Zero is correct for text. Checked explicitly rather than by relaxing
    the assertion, because "no marker" is also what a broken tied rendering
    looks like."""
    m = ms.matched_example(event(), prior="text")
    assert m["prob_marker_prompt"].count(ms.MARKER_IN) == 0
    assert m["prob_inputs"] == [0.33]


def test_the_head_target_is_the_same_number_the_text_arm_writes():
    e = event(p1=0.4237)
    m = ms.matched_example(e)
    assert m["head_target"] == m["target"] == 0.424
    assert "0.424" in m["baseline_completion"]


def test_the_recorded_prior_is_the_one_the_model_receives():
    """The prompt renders the prior with f"{p0:.3f}" and the tied channel
    recovers its value from those digits, so the number reaching the model is
    the ROUNDED one. Recording the raw float is wrong twice: prob_inputs is
    what scripts/fit_prob_input.py trains the channel against, so the fit
    would chase a target the hook never injects; and the preflight's
    round-trip check reports the half-step as a channel fault, which it did
    at 5.0e-04."""
    e = event(p0=0.62449)
    assert ms.prior_of(e) == 0.624
    m = ms.matched_example(e, prior="tied")
    assert m["p_before"] == 0.624
    assert m["prob_inputs"] == [0.624]
    assert "<|prob_in|>0.624" in m["prob_marker_prompt"]


def test_both_channels_carry_three_decimals():
    """The tie must transmit the SAME number through a different channel, not
    a more precise one -- otherwise it wins on label precision rather than on
    what it does at inference."""
    e = event(p0=0.62449)
    text = ms.render_prompt(e, "prob_marker", prior="text")
    tied = ms.render_prompt(e, "prob_marker", prior="tied")
    assert "0.624" in text and "0.62449" not in text
    assert "0.624" in tied and "0.62449" not in tied


def test_the_rl_rows_record_the_same_rounded_prior():
    r = ms.rl_rows([event(p0=0.62449)], "baseline", repeats=1)[0]
    assert r["extra_info"]["p_before"] == 0.624


