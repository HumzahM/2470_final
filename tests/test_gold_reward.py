"""The RL reward on gold IS the eval metric, so RL optimises what is scored."""

from __future__ import annotations

import importlib.util
import math
import pathlib
import random

import pytest

from prob_token.gold_reward import (CLAMP, UNPARSED_PENALTY, clip,
                                    compute_score, gold_kl)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _cv():
    spec = importlib.util.spec_from_file_location(
        "cv_gold_corpus", ROOT / "scripts/cv_gold_corpus.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_reward_equals_minus_the_eval_metric():
    cv = _cv()
    assert CLAMP == cv.CLAMP, "the reward and the eval clamp differently"
    rnd = random.Random(0)
    for _ in range(500):
        p1 = rnd.uniform(0.005, 0.995)
        p = rnd.choice([rnd.random(), 0.0, 1.0, 0.0005, 0.9999])
        r = compute_score(solution_str=f"<probability>{p}</probability>",
                          extra_info={"p_after": p1, "p_before": 0.5})
        assert r["score"] == pytest.approx(-cv.METRICS["kl"](p1, cv.clip(p)))


def test_a_pinned_wrong_answer_costs_far_more_than_a_good_one_earns():
    """The edge rule RL is expected to learn, carried by the reward itself."""
    pinned = compute_score(solution_str="<probability>1.0</probability>",
                           extra_info={"p_after": 0.4, "p_before": 0.3})
    close = compute_score(solution_str="<probability>0.45</probability>",
                          extra_info={"p_after": 0.4, "p_before": 0.3})
    assert pinned["score"] < -2.5
    assert close["score"] > -0.01


def test_unparsed_is_the_prior_minus_a_penalty():
    r = compute_score(solution_str="I ran out of tokens and never answe",
                      extra_info={"p_after": 0.8, "p_before": 0.3})
    assert r["parsed"] == 0.0
    assert r["score"] == pytest.approx(-gold_kl(0.8, 0.3) - UNPARSED_PENALTY)


def test_running_out_of_budget_never_beats_answering_with_the_prior():
    """Without the penalty these would tie, and a policy that learned to
    ramble past its budget would look neutral to the reward."""
    info = {"p_after": 0.7, "p_before": 0.3}
    silent = compute_score(solution_str="...", extra_info=info)
    prior = compute_score(solution_str="<probability>0.3</probability>",
                          extra_info=info)
    assert silent["score"] < prior["score"]


def test_every_returned_value_is_a_float_so_verl_can_log_it():
    for s in ("<probability>0.6</probability>", "nothing"):
        r = compute_score(solution_str=s, extra_info={"p_after": 0.6,
                                                      "p_before": 0.5})
        assert all(isinstance(v, float) for v in r.values()), r


def test_the_reward_is_never_positive():
    """0.0 is the best possible score -- which is also what VeRL records for a
    timed-out reward, so a positive value anywhere would mean the scale has
    moved under that assumption."""
    rnd = random.Random(1)
    for _ in range(300):
        r = compute_score(solution_str=f"<probability>{rnd.random()}</probability>",
                          extra_info={"p_after": rnd.uniform(0.01, 0.99),
                                      "p_before": rnd.uniform(0.01, 0.99)})
        assert r["score"] <= 1e-12


def test_a_binary_row_is_rewarded_by_brier_in_both_arms():
    """data.binary's rows ask for Brier; the text reward and the head's agree."""
    import prob_token.verl09_marker as vm
    from prob_token.gold_reward import compute_score
    r = compute_score(solution_str="<probability>0.7</probability>", ground_truth="1.0",
                      extra_info={"p_after": 1.0, "p_before": 0.285, "reward": "brier"})
    assert r["score"] == pytest.approx(-(0.3 ** 2)) and r["brier"] == 1.0
    s, _, ok = vm.marker_score(0.7, 1.0, 0.285, brier=True)
    assert s == pytest.approx(r["score"]) and ok == 1.0
    # a row without the field keeps the KL reward
    k = compute_score(solution_str="<probability>0.7</probability>", ground_truth="1.0",
                      extra_info={"p_after": 1.0, "p_before": 0.285})
    assert k["brier"] == 0.0 and k["score"] == pytest.approx(-k["kl"])
