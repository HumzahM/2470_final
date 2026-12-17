"""The scale-aware metrics, and why they sit beside MAE rather than replace it.

MAE calls 0.05 -> 0.06 and 0.95 -> 0.96 the same miss, and more importantly
it charges the same for a 0.10 error at p=0.05 as at p=0.45. On the moved
cut that mattered: every prompt variant beat the do-nothing rule by at most
0.0008 MAE and every one LOST to it under KL, the best by 4%. The MAE edge
was the metric flattering small absolute errors on low-probability events.

MAE and MSE stay in the summary because every number this project has
reported was measured with them.
"""

from __future__ import annotations

import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prob_token.scoring import (  # noqa: E402
    LOG_EPS,
    kl_bernoulli,
    logit,
    summarise,
)


class TestTheSameErrorCostsMoreAtTheEdge:
    def test_a_tenth_at_five_percent_beats_a_tenth_at_half(self):
        """The whole reason for the metric: 2.5x, same MAE."""
        edge = kl_bernoulli(0.05, 0.15)
        middle = kl_bernoulli(0.45, 0.55)
        assert edge > 2 * middle, (edge, middle)

    def test_mae_cannot_tell_them_apart(self):
        a = summarise([(0.15, 0.05)], 1)
        b = summarise([(0.55, 0.45)], 1)
        assert a["mae"] == pytest.approx(b["mae"])
        assert a["kl"] > 2 * b["kl"]

    def test_it_is_zero_only_when_exact(self):
        assert kl_bernoulli(0.37, 0.37) == pytest.approx(0.0)
        for q in (0.01, 0.2, 0.5, 0.9):
            assert kl_bernoulli(q, q + 0.05) > 0
            assert kl_bernoulli(q, q - 0.005) > 0

    def test_it_grows_toward_the_wrong_boundary(self):
        """A confident miss has to be expensive, or shrinking every update
        toward the prior wins -- which is what MAE rewards here."""
        xs = [kl_bernoulli(0.6, p) for p in (0.4, 0.2, 0.05, 0.001)]
        assert xs == sorted(xs), xs


class TestTheClampMatchesTheTarget:
    def test_the_epsilon_is_the_one_target_of_uses(self):
        """data.market_sft.target_of clamps to 1e-3; a metric with a
        different floor would score a target the data cannot contain."""
        from data.market_sft import DECIMALS
        assert LOG_EPS == pytest.approx(10.0 ** (-DECIMALS))

    def test_zero_and_one_are_finite(self):
        for q, p in ((0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0),
                     (0.0, 1.0)):
            v = kl_bernoulli(q, p)
            assert math.isfinite(v), (q, p, v)

    def test_logit_is_finite_at_the_ends(self):
        assert math.isfinite(logit(0.0)) and math.isfinite(logit(1.0))
        assert logit(0.5) == pytest.approx(0.0)


class TestTheSummaryKeepsWhatWasAlreadyMeasured:
    def test_mae_and_mse_are_still_reported(self):
        s = summarise([(0.3, 0.4), (0.6, 0.5)], 2)
        assert "mae" in s and "mse" in s

    def test_the_new_keys_are_present(self):
        s = summarise([(0.3, 0.4), (0.6, 0.5)], 2)
        assert "kl" in s and "logit_mae" in s

    def test_an_empty_set_still_reports_a_format_failure(self):
        s = summarise([], 10)
        assert s == {"n": 0, "format_fail": 1.0}

    def test_the_report_knows_the_new_keys_are_not_channels(self):
        """format_report iterates the summary and calls .get('n') on each
        value, so a scalar added at the top level crashes it after the
        generation has run (job 294772). These two live INSIDE a channel's
        dict, which is where this test checks they are."""
        s = summarise([(0.3, 0.4)], 1)
        assert isinstance(s["kl"], float)
        assert isinstance(s["logit_mae"], float)
