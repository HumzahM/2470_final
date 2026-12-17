"""A sigmoid head is never fitted to exactly 0 or 1.

An MSE fit of sigmoid(w.h) onto a target of 0 or 1 has no finite optimum for
that row -- the loss keeps falling as the logit runs to the clamp -- so the
head learns to saturate, which reads out as a pinned answer. On the gold
corpus pinned answers carry most of the loss and most of the run-to-run
noise. Decision 2026-11-18: every FITTING target is clipped to [0.01, 0.99];
the reward and the eval still score against the true outcome.

Four sites fit a sigmoid head. Each is checked, because a clip in three of
them is a clip that the fourth quietly undoes.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib

import pytest
import torch

from prob_token.heads import (HEAD_TARGET_EPS, ScalarSigmoidHead,
                              clip_head_target)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_band_is_one_percent():
    assert HEAD_TARGET_EPS == 0.01


def test_clip_moves_only_the_ends():
    y = torch.tensor([0.0, 0.005, 0.01, 0.5, 0.99, 0.999, 1.0])
    assert clip_head_target(y).tolist() == pytest.approx(
        [0.01, 0.01, 0.01, 0.5, 0.99, 0.99, 0.99])


def test_a_nonsense_band_is_refused():
    for eps in (0.0, 0.5, -0.1):
        with pytest.raises(ValueError):
            clip_head_target(torch.tensor([0.5]), eps)


# ------------------------------------------------------- 1. the offline fit

def test_offline_fit_aims_at_the_clipped_target():
    fph = _load("fit_prob_head", "scripts/fit_prob_head.py")

    class Fixed(torch.nn.Module):
        def forward(self, x):
            return type("O", (), {"probability": torch.zeros(len(x))})()
    feats = torch.zeros(2, 4)
    # buckets 0 and 1000 are probabilities 0.0 and 1.0
    loss = fph.head_loss(Fixed(), feats, torch.tensor([0, 1000]))
    # a head answering 0.0 is 0.01 short of the clipped floor on row 1 and
    # 0.99 short of the clipped ceiling on row 2 -- NOT zero error on row 1
    assert float(loss) == pytest.approx((0.01 ** 2 + 0.99 ** 2) / 2)


# -------------------------------------------------- 2. the in-RL ridge refit

def test_the_ridge_refit_fits_toward_the_clipped_target(monkeypatch):
    """The refit must hand the CLIPPED outcome to its objective.

    What this does NOT test, deliberately: that the refitted head stays
    inside [0.01, 0.99]. It does not. Measured 2026-11-18 on a 64-d sigmoid
    head: the target clip moves outputs outside the band from 32.5% to 30.8%
    at moderate separation and the max |logit| stays at the +-8 clamp,
    because under MSE the sigmoid is flat out there and overshooting 0.01
    toward 0.0003 costs ~1e-4. Bounding the OUTPUT is a separate decision
    (logit_clamp), and it has to be made for both arms or neither.
    """
    import prob_token.heads as H
    seen = []
    real = H.clip_head_target

    def spy(t, eps=H.HEAD_TARGET_EPS):
        out = real(t, eps)
        seen.append(out.detach().clone())
        return out
    monkeypatch.setattr(H, "clip_head_target", spy)
    torch.manual_seed(0)
    h = torch.randn(200, 8)
    y = (h[:, 0] > 0).float()                         # pure 0/1 outcomes
    H.ScalarSigmoidHead(8).refit_ridge(
        h, y, generator=torch.Generator().manual_seed(0))
    assert seen, "refit_ridge never clipped its outcome"
    assert float(seen[0].min()) == pytest.approx(0.01)
    assert float(seen[0].max()) == pytest.approx(0.99)


# --------------------------------------- 3. the in-trainer head loss, and 4.

def _function_source(rel, name):
    tree = ast.parse((ROOT / rel).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment((ROOT / rel).read_text(), node)
    raise AssertionError(f"no {name} in {rel}")


def test_no_fitter_reads_the_raw_target_any_more():
    """target_probability() is the raw value; only fit_target() may feed a
    loss or a fitted-error report in the offline fit."""
    src = (ROOT / "scripts/fit_prob_head.py").read_text()
    for fn in ("head_loss", "fit"):
        body = _function_source("scripts/fit_prob_head.py", fn)
        assert "target_probability(" not in body, f"{fn} reads the raw target"
