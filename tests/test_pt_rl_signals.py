"""The prob token's own training signals: pathwise term and dense credit."""
import math

import pytest

torch = pytest.importorskip("torch")

from prob_token import pt_rl_signals as sig  # noqa: E402
from prob_token.gold_reward import gold_kl  # noqa: E402


def test_bernoulli_kl_is_the_metrics_kl():
    for t, p in [(0.3, 0.5), (0.9, 0.2), (0.0, 0.4), (1.0, 0.7)]:
        assert sig.bernoulli_kl(t, p) == pytest.approx(gold_kl(t, p), rel=1e-9)
        assert float(sig.bernoulli_kl(t, torch.tensor(p, dtype=torch.float64))) \
            == pytest.approx(gold_kl(t, p), rel=1e-9)


def test_pathwise_loss_only_at_targets_and_seq_mean_normalised():
    hp = torch.tensor([[0.2, 0.5, 0.9], [0.4, 0.4, 0.4]], dtype=torch.float64, requires_grad=True)
    tgt = torch.zeros(2, 3, dtype=torch.float64)
    tgt[0, 1] = 1.0 + 0.8                     # row 0: marker at t=1, p_after 0.8
    loss, n, kl_sum = sig.pathwise_loss(hp, tgt, dp_size=2, global_batch_size=4)
    want = sig.bernoulli_kl(0.8, float(sig.soft_clip(0.5)))
    assert n == 1 and kl_sum == pytest.approx(want)
    assert float(loss) == pytest.approx(want / 4 * 2)
    loss.backward()
    g = hp.grad
    assert torch.count_nonzero(g) == 1 and g[0, 1] < 0     # pushes p up toward 0.8
    # analytic d/dp KL(t || c(p)) = (1-2C) * (c - t) / (c (1 - c))
    c = float(sig.soft_clip(0.5))
    assert float(g[0, 1]) == pytest.approx((1 - 2 * sig.CLAMP) * (c - 0.8) / (c * (1 - c)) / 2)


def test_pathwise_loss_with_no_marker_keeps_the_graph_and_is_zero():
    hp = torch.full((1, 4), 0.3, requires_grad=True)
    loss, n, _ = sig.pathwise_loss(hp, torch.zeros(1, 4), 1, 1)
    assert n == 0 and float(loss) == 0.0
    loss.backward()
    assert torch.count_nonzero(hp.grad) == 0


def test_soft_clip_keeps_a_gradient_at_the_edges():
    p = torch.tensor([0.0, 1.0], requires_grad=True)
    sig.bernoulli_kl(0.5, sig.soft_clip(p)).sum().backward()
    assert torch.all(p.grad.abs() > 0)


def test_encode_target():
    row = sig.encode_target(5, 3, 0.25)
    assert row.tolist() == [0, 0, 0, 1.25, 0]
    assert sig.encode_target(5, None, 0.25).sum() == 0


def test_segment_starts_after_each_boundary_never_the_last_token():
    NL = 9
    ids = [1, 2, NL, 3, 4, NL, 5, NL, 6]
    assert sig.segment_starts(ids, {NL}, end=len(ids)) == [0, 3, 6, 8]
    # stops at the marker: boundaries at or after `end` do not open segments
    assert sig.segment_starts(ids, {NL}, end=5) == [0, 3]


def test_segment_starts_thinned():
    ids = [9, 1] * 100
    st = sig.segment_starts(ids, {9}, end=len(ids))
    assert len(st) <= sig.MAX_SEGMENTS + 1 and st[0] == 0


def test_dense_row_credits_telescope_to_outcome_minus_phi0():
    pa, outcome = 0.8, -0.05
    starts, probes = [0, 4, 7], [0.3, 0.6, 0.75]
    row = sig.dense_row(10, starts, probes, outcome, pa)
    phi0 = -sig.bernoulli_kl(pa, sig.soft_clip(0.3))
    credits = [float(row[s]) for s in starts]
    assert sum(credits) == pytest.approx(outcome - phi0)
    assert float(row[-1]) == pytest.approx(outcome)
    assert all(c > 0 for c in credits[:2])          # probes moved toward 0.8


def test_dense_advantage_group_normalised_and_forward_filled():
    pa = 0.8
    r1 = sig.dense_row(6, [0, 3], [0.3, 0.7], -0.02, pa)
    r2 = sig.dense_row(6, [0, 3], [0.3, 0.2], -0.9, pa)
    r = torch.stack([r1, r2])
    mask = torch.ones(2, 6)
    adv, ret = sig.dense_advantage(r, mask, ["u", "u"], beta=1.0)
    std = torch.tensor([-0.02, -0.9]).std()
    a_out = (torch.tensor([-0.02, -0.9]) - torch.tensor([-0.02, -0.9]).mean()) / (std + 1e-6)
    # segment 0 spans tokens 0..2 with r[i,0]'s credit, segment 1 spans 3..5
    c_std = torch.tensor([float(r1[0]), float(r1[3]), float(r2[0]), float(r2[3])]).std()
    for i, row in enumerate([r1, r2]):
        for t in range(6):
            seg = 0 if t < 3 else 3
            assert float(adv[i, t]) == pytest.approx(float(a_out[i] + row[seg] / (c_std + 1e-6)), rel=1e-5)
    # beta = 0 reduces to GRPO's outcome advantage on every token
    adv0, _ = sig.dense_advantage(r, mask, ["u", "u"], beta=0.0)
    assert torch.allclose(adv0, a_out.unsqueeze(1).expand(2, 6), atol=1e-6)


def test_dense_advantage_respects_padding():
    r = torch.zeros(1, 6)
    r[0, 0] = 0.1
    r[0, 3] = -0.5                      # outcome at the last VALID token
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.float32)
    adv, _ = sig.dense_advantage(r, mask, ["a"], beta=1.0)
    assert torch.all(adv[0, 4:] == 0)
    assert float(adv[0, 0]) == pytest.approx(0.1 / (1 + 1e-6), rel=1e-5)   # one credit: std 1
    assert math.isfinite(float(adv.sum()))


def test_pathwise_loss_token_weighs_the_marker_as_one_token():
    hp = torch.tensor([[0.2, 0.5, 0.9], [0.4, 0.4, 0.4]], dtype=torch.float64, requires_grad=True)
    tgt = torch.zeros(2, 3, dtype=torch.float64)
    tgt[0, 1] = 1.0 + 0.8
    loss, n, kl_sum = sig.pathwise_loss_token(hp, tgt, dp_size=2, batch_num_tokens=1000)
    want = sig.bernoulli_kl(0.8, float(sig.soft_clip(0.5)))
    assert n == 1 and kl_sum == pytest.approx(want)
    assert float(loss) == pytest.approx(want / 1000 * 2)
    # same per-marker weight as one token of a token-mean policy loss
    seq, _, _ = sig.pathwise_loss(hp, tgt, dp_size=2, global_batch_size=4)
    assert float(loss) / float(seq) == pytest.approx(4 / 1000)
    with pytest.raises(RuntimeError):
        sig.pathwise_loss_token(hp, tgt, 1, None)
