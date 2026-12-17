"""--solver ridge: the n << p head fit, held out by cluster."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _fph():
    spec = importlib.util.spec_from_file_location(
        "fit_prob_head", ROOT / "scripts/fit_prob_head.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _problem(n=220, d=512, seed=0):
    """A low-rank signal buried in a wide hidden state -- the gold regime."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 4, generator=g)
    mix = torch.randn(4, d, generator=g)
    feats = z @ mix + 0.5 * torch.randn(n, d, generator=g)
    p = torch.sigmoid(z[:, 0] * 1.5)
    targets = (p * 1000).round().long()
    groups = [f"c{i // 2}" for i in range(n)]          # 2 rows per cluster
    return feats, targets, groups


def test_ridge_beats_a_constant_on_held_out_clusters():
    fph = _fph()
    from prob_token.heads import ScalarSigmoidHead
    feats, targets, groups = _problem()
    head = ScalarSigmoidHead(feats.shape[1])
    hist, val_idx, best = fph.fit_ridge(head, feats, targets, groups,
                                        val_frac=0.2, seed=0)
    y = fph.fit_target(targets).float()
    tr = torch.ones(len(feats), dtype=torch.bool)
    tr[val_idx] = False
    const = float(((y[val_idx] - y[tr].mean()) ** 2).mean())
    assert hist[best]["val/loss"] < 0.6 * const, (hist[best]["val/loss"], const)


def test_the_held_out_rows_are_whole_clusters():
    fph = _fph()
    from prob_token.heads import ScalarSigmoidHead
    feats, targets, groups = _problem()
    _, val_idx, _ = fph.fit_ridge(ScalarSigmoidHead(feats.shape[1]), feats,
                                  targets, groups, val_frac=0.2, seed=0)
    held = {groups[i] for i in val_idx.tolist()}
    trained = {groups[i] for i in range(len(groups)) if i not in set(val_idx.tolist())}
    assert not held & trained, "a cluster is on both sides of the split"


def test_the_saved_head_is_refitted_on_every_row():
    """The reported error comes from a held-out fit; the SAVED head must use
    all the data, or the held-out rows are simply thrown away."""
    fph = _fph()
    from prob_token.heads import ScalarSigmoidHead
    feats, targets, groups = _problem()
    head = ScalarSigmoidHead(feats.shape[1])
    calls = []
    real = head.refit_ridge

    def spy(h, y, **kw):
        calls.append(len(h))
        return real(h, y, **kw)
    head.refit_ridge = spy
    fph.fit_ridge(head, feats, targets, groups, val_frac=0.2, seed=0)
    assert calls[-1] == len(feats)
    assert calls[0] < len(feats)


def test_the_feature_cache_carries_the_clusters():
    src = (ROOT / "scripts/fit_prob_head.py").read_text()
    assert '"groups": group_ids' in src
    assert 'group_ids = list(blob.get("groups") or [])' in src


def test_the_chat_format_defaults_to_ridge_and_everything_else_to_adam():
    """The gold pipeline gets the solver that won 10/10; older callers keep
    the behaviour every existing head was fitted with."""
    src = (ROOT / "scripts/fit_prob_head.py").read_text()
    assert 'default="auto"' in src
    assert 'args.solver = "ridge" if args.chat_format else "adam"' in src
