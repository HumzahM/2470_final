"""The sampled head (PT_HEAD_PG): the marker's number as a policy action."""
import json
import math
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from prob_token import pt_refit  # noqa: E402
from prob_token import verl09_marker as vm  # noqa: E402
from prob_token.pt_rl_signals import head_pg_loss  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _rows(mu_new, mu_old, z, adv, marker_at=1, L=3):
    bs = len(z)
    M = torch.zeros(bs, L, dtype=torch.bool)
    Z, MO = torch.zeros(bs, L), torch.zeros(bs, L)
    MN = torch.zeros(bs, L)
    for i in range(bs):
        M[i, marker_at] = True
        Z[i, marker_at], MO[i, marker_at] = z[i], mu_old[i]
        MN[i, marker_at] = mu_new[i]
    MN.requires_grad_(True)
    return MN, MO, Z, M, torch.tensor(adv, dtype=torch.float32)


def test_ratio_is_one_on_policy_and_the_gradient_is_reinforce():
    # on policy: d/dmu of -A * lp(z; mu) = -A (z - mu) / sigma^2
    mu, z, a, sig = [0.3, -0.5], [1.0, -1.5], [2.0, -1.0], 0.5
    MN, MO, Z, M, A = _rows(mu, mu, z, a)
    loss, st = head_pg_loss(MN, MO, Z, M, A, sig, 0.2, 1, 10)
    assert st["ratio_mean"] == pytest.approx(1.0)
    loss.backward()
    for i in range(2):
        want = -a[i] * (z[i] - mu[i]) / sig ** 2 / 10
        assert float(MN.grad[i, 1]) == pytest.approx(want, rel=1e-5)
    assert float(MN.grad[:, 0].abs().sum() + MN.grad[:, 2].abs().sum()) == 0.0


def test_a_good_sample_pulls_the_mean_toward_it():
    MN, MO, Z, M, A = _rows([0.0], [0.0], [1.0], [1.0])
    loss, _ = head_pg_loss(MN, MO, Z, M, A, 0.5, 0.2, 1, 1)
    loss.backward()
    assert float(MN.grad[0, 1]) < 0             # descent raises mu toward z


def test_the_clip_stops_the_gradient_past_one_plus_eps():
    # mu already moved far toward z with A > 0: ratio > 1.2, clipped, no grad
    MN, MO, Z, M, A = _rows([0.9], [0.0], [1.0], [1.0])
    loss, st = head_pg_loss(MN, MO, Z, M, A, 0.5, 0.2, 1, 1)
    assert st["clipfrac"] == 1.0
    loss.backward()
    assert float(MN.grad.abs().sum()) == 0.0


def test_each_marker_weighs_one_token_of_the_token_mean():
    MN, MO, Z, M, A = _rows([0.0], [0.0], [1.0], [1.0])
    l1, _ = head_pg_loss(MN, MO, Z, M, A, 0.5, 0.2, 2, 100)
    l2, _ = head_pg_loss(MN, MO, Z, M, A, 0.5, 0.2, 2, 200)
    assert float(l1) == pytest.approx(2 * float(l2))
    with pytest.raises(RuntimeError):
        head_pg_loss(MN, MO, Z, M, A, 0.5, 0.2, 1, None)


def test_predict_logit_is_the_saved_heads_logit():
    from prob_token.heads import ScalarSigmoidHead
    torch.manual_seed(0)
    head = ScalarSigmoidHead(8)
    r = pt_refit.OnPolicyRefit(head)
    H = torch.randn(5, 8)
    got = r.predict_logit(H)
    with torch.no_grad():
        want = head.double().logits(H.double())
    assert torch.allclose(got, want, atol=1e-6)
    assert torch.allclose(torch.sigmoid(got), r.predict(H), atol=1e-9)


def test_env_knobs(monkeypatch):
    monkeypatch.delenv("PT_HEAD_PG", raising=False)
    assert vm.head_pg_coef() == 0.0 and not vm._grad_head_on()
    monkeypatch.setenv("PT_HEAD_PG", "2")
    assert vm.head_pg_coef() == 2.0 and vm._grad_head_on()
    monkeypatch.setenv("PT_HEAD_SIGMA", "0")
    with pytest.raises(RuntimeError):
        vm.head_sigma()


def test_launcher_requires_refit_and_force_for_the_sampled_head():
    src = (ROOT / "pythia" / "slurm_rl_verl09.sh").read_text()
    assert "PT_HEAD_PG needs PT_REFIT=1 and PT_FORCE_MARKER=1" in src
    assert "export PT_HEAD_PG PT_HEAD_SIGMA PT_HEAD_CLIP PT_HEAD_SEED PT_HEAD_PG_CENTER" in src
    assert '${PT_HEAD_PG}s${PT_HEAD_SIGMA}' in src


# ------------------------------------------------- post-training eval head

def test_read_probabilities_dumps_the_read_state_at_each_depth():
    from prob_token.infer_readout import read_probabilities

    class _Tok:
        def __call__(self, texts, return_tensors=None, padding=None,
                     truncation=None, return_offsets_mapping=False):
            width = max(len(t) for t in texts)
            ids = [[ord(c) for c in t] + [0] * (width - len(t)) for t in texts]
            mask = [[1] * len(t) + [0] * (width - len(t)) for t in texts]
            offs = [[(i, i + 1) for i in range(len(t))] + [(0, 0)] * (width - len(t))
                    for t in texts]
            out = {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
            if return_offsets_mapping:
                out["offset_mapping"] = torch.tensor(offs)
            return out

    class _Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.unused = torch.nn.Parameter(torch.zeros(1))

        def forward(self, h, sample=False):
            return type("R", (), {"probability": torch.tensor([0.5])})()

    class _Layer(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.k = k

        def forward(self, x):
            return (x + 100.0 * self.k,)

    class _Base(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Layer(k + 1) for k in range(3)])

        def forward(self, input_ids=None, attention_mask=None):
            pos = torch.arange(input_ids.shape[1], dtype=torch.float32)
            x = pos.reshape(1, -1, 1).expand(input_ids.shape[0], -1, 2).contiguous()
            for lyr in self.layers:
                x = lyr(x)[0]
            return type("R", (), {"last_hidden_state": -x})()   # "final norm"

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Base()
            self.p = torch.nn.Parameter(torch.zeros(1))

    dump = []
    got = read_probabilities(_Model(), _Tok(), ["ab", "ab"], ["xM", "xy"], ord("M"),
                             _Head(), batch_size=2, dump_layers=(1, 3), dump=dump)
    assert got[1] is None and dump[1] is None
    # marker at index 3 of "abxM", read at t-1 = 2; layer 1 adds 100,
    # all three add 600, the final state is negated
    assert dump[0].shape == (2, 2)
    assert float(dump[0][0, 0]) == pytest.approx(102.0)
    assert float(dump[0][1, 0]) == pytest.approx(-602.0)
    assert all(not m._forward_hooks for m in _Model().model.layers)


def _blob(n, d, layers, seed, w):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, len(layers), 3, d, generator=g)
    y = torch.sigmoid(X[:, -1, 0] @ w)
    meta = [{"cluster_id": f"c{i // 3}", "p_before": 0.5, "p_after": float(y[i]),
             "own": 0.5} for i in range(n)]
    return X, meta


def test_own_fits_on_train_and_scores_the_eval_rows(tmp_path):
    d, layers = 6, [2, 4]
    w = torch.randn(d, generator=torch.Generator().manual_seed(3))
    Xtr, mtr = _blob(240, d, layers, 1, w)
    torch.save({"layers": layers, "pools": ("at", "last8", "resp"),
                "train": {"X": Xtr.half(), "meta": mtr, "skipped": 0},
                "test": {"X": Xtr[:5].half(), "meta": mtr[:5], "skipped": 0}},
               tmp_path / "f.pt")
    Xo, mo = _blob(40, d, layers, 2, w)
    X = [Xo[i, :, 0].half() for i in range(40)]
    X[0] = None                                    # no marker: scored as p_before
    torch.save({"layers": layers, "event_id": [f"e{i}" for i in range(40)],
                "cluster_id": [m["cluster_id"] for m in mo],
                "p_before": [0.5] * 40, "p_after": [m["p_after"] for m in mo], "X": X},
               tmp_path / "own.pt")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "head_probe_study.py"), "own",
                        "--features", str(tmp_path / "f.pt"), "--own", str(tmp_path / "own.pt"),
                        "--out", str(tmp_path / "o.json"), "--threads", "1"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["n_missing"] == 1 and len(res["cells"]) == 4
    best = {(c["layer"], c["fit"]): c for c in res["cells"]}
    assert best[(4, "kl")]["kl_hold"] < 0.5          # the informative layer reads well
    assert best[(4, "kl")]["p"][0] == 0.5            # the missing row is the prior
    assert all(math.isfinite(c["kl_hold"]) for c in res["cells"])


def test_grpo_advantage_matches_verl():
    ca = pytest.importorskip("verl.trainer.ppo.core_algos")
    import numpy as np
    r = torch.tensor([1.0, 0.0, 3.0, -1.0, 2.0])
    g = ["a", "a", "b", "b", "c"]
    want, _ = ca.compute_grpo_outcome_advantage(
        torch.cat([torch.zeros(5, 2), r[:, None]], 1), torch.ones(5, 3), np.array(g))
    got = vm.grpo_advantage(r.tolist(), g)
    assert got == pytest.approx(want[:, -1].tolist(), abs=1e-5)


def test_centred_surrogate_gradient_is_the_coefficient():
    mu = torch.zeros(3, 2, requires_grad=True)
    c = torch.tensor([[0.0, 2.0], [0.0, -1.0], [0.0, -1.0]])
    m = torch.zeros(3, 2, dtype=torch.bool); m[:, 1] = True
    from prob_token.pt_rl_signals import head_pg_loss_centered
    loss, _ = head_pg_loss_centered(mu, c, m, 1, 4)
    loss.backward()
    assert mu.grad[:, 1].tolist() == pytest.approx([0.5, -0.25, -0.25])
    assert float(mu.grad[:, 0].abs().sum()) == 0.0
