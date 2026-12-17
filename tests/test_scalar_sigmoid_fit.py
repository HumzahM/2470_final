"""The scalar-sigmoid head is fittable, and comparable to the digit head.

`p = sigmoid(w.h + b)` is what ScalarSigmoidHead's own docstring calls "the
simplest intervention and the brief's default preference", and before
2026-10-26 it had never been fitted or run: it appears in
configs/prob_marker.yaml and notes/decisions.md and in no slurm log, and there
is no prob_head_scalar_sigmoid.pt on durable.

Two things had to change for it to be testable, and both are load-bearing:

1. fit_prob_head.py dispatched every unknown variant to
   EncoderSimilarityHead(build_encoder(variant)), so --variant scalar_sigmoid
   would have raised a KeyError on the encoder registry.
2. The fitting loss was negative log-likelihood of the target bucket. A
   deterministic scalar readout has no distribution over the grid, so NLL is
   undefined for it -- head.distribution does not exist and the loss raises
   AttributeError partway through the first epoch, after a GPU has already
   been spent extracting features.

The second point is also a FAIRNESS constraint, which is why --objective is
shared rather than per-variant. head_log_prob's docstring states the rule:
routing every head through one objective is what makes a difference in the
result "the readout and not the loss". Fitting sigmoid by MSE against a digit
head fitted by NLL would break exactly that.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[1]


def _fph():
    spec = importlib.util.spec_from_file_location(
        "fph", REPO / "scripts" / "fit_prob_head.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _data(n=240, h=32, seed=0):
    """Features whose signal survives the head's LayerNorm.

    ProbHead applies prenorm=LayerNorm by default. A first version of this
    helper added ``true_p * 3`` to EVERY dimension, which is a pure shift of
    the per-row mean -- precisely what LayerNorm subtracts away. Both heads
    then sat at their initialisation (the sigmoid is zero-init, so p = 0.5 and
    MSE = 1/12 on uniform targets) and the test failed against the code rather
    than against the data. The signal has to be a DIRECTION, mean-zero across
    dimensions, to pass through the norm.
    """
    torch.manual_seed(seed)
    true_p = torch.rand(n)
    w = torch.randn(h)
    w = w - w.mean()
    w = w / w.norm()
    feats = torch.randn(n, h) * 0.3 + true_p[:, None] * w * 6.0
    return feats, (true_p * 1000).round().long()


def test_target_probability_does_not_consult_the_head():
    """It used to read head.n_buckets, which a scalar head does not have."""
    fph = _fph()
    t = torch.tensor([0, 500, 1000])
    p = fph.target_probability(t)
    assert torch.allclose(p, torch.tensor([0.0, 0.5, 1.0], dtype=p.dtype))


def test_mse_loss_is_differentiable_for_a_deterministic_head():
    """Otherwise fit() would silently no-op on the sigmoid."""
    from prob_token.heads import ScalarSigmoidHead
    fph = _fph()
    feats, targets = _data(n=16)
    head = ScalarSigmoidHead(32)
    loss = fph.head_loss(head, feats, targets, "mse")
    loss.backward()
    g = head.proj.weight.grad
    assert g is not None and torch.any(g != 0), (
        "no gradient reached the projection, so fitting it is a no-op"
    )


def test_nll_is_gone_rather_than_guarded():
    """It used to be the DEFAULT, and it could only ever raise.

    nll is negative log-likelihood of the target bucket, which needs the head
    to define a distribution over the retired 1001-point grid. No surviving
    head does: ScalarSigmoidHead and MLPSigmoidHead have no ``distribution``,
    no ``digits_of`` and no ``log_prob_of``. So the old arrangement was a
    crashing default plus a CLI guard to catch it before a GPU was spent
    extracting features. Removing the objective removes the need for the
    guard, and argparse refuses the flag value outright.
    """
    from prob_token.heads import MLPSigmoidHead, ScalarSigmoidHead
    fph = _fph()
    feats, targets = _data(n=8)
    for head in (ScalarSigmoidHead(32), MLPSigmoidHead(32, width=8)):
        for attr in ("digits_of", "distribution", "log_prob_of"):
            assert not hasattr(head, attr), (
                f"{type(head).__name__} grew {attr}; if a readout with a "
                "distribution ever comes back, nll comes back with it"
            )
        with pytest.raises(ValueError, match="only one"):
            fph.head_loss(head, feats, targets, "nll")

    src = (REPO / "scripts" / "fit_prob_head.py").read_text()
    assert not hasattr(fph, "head_log_prob"), \
        "head_log_prob has no caller and no head that satisfies it"
    assert 'default="mse"' in src, "mse must be the default, not a flag to remember"


def test_mse_is_the_only_objective_the_cli_accepts():
    """The fairness rule: one objective across arms. With one objective left,
    the rule holds by construction rather than by remembering the flag."""
    src = (REPO / "scripts" / "fit_prob_head.py").read_text()
    assert '"--objective"' in src
    assert 'choices=("mse",)' in src


def test_mse_still_fits(monkeypatch):
    """The surviving objective has to actually produce a gradient."""
    import torch
    from prob_token.heads import ScalarSigmoidHead
    fph = _fph()
    feats, targets = _data(n=32)
    head = ScalarSigmoidHead(32)
    loss = fph.head_loss(head, feats, targets, "mse")
    assert loss.requires_grad, "no gradient means nothing is being fitted"
    loss.backward()
    grads = [q.grad for q in head.parameters() if q.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)


