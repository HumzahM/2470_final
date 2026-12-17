"""Layer heads: a head that carries the depth it reads (spec["layer"]) and a
fixed per-channel standardisation, read at that depth by the eval, the RL
worker and the per-step refit."""
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from prob_token import pt_refit  # noqa: E402
from prob_token import verl09_marker as vm  # noqa: E402
from prob_token.heads import ScalarSigmoidHead, Standardize, build_from_spec, head_layer  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _layer_head(d=4, layer=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = ScalarSigmoidHead(d, prenorm="standardize")
    with torch.no_grad():
        h.prenorm.mean.copy_(torch.randn(d, generator=g))
        h.prenorm.inv_std.copy_(torch.rand(d, generator=g) + 0.5)
        h.proj.weight.copy_(torch.randn(1, d, generator=g) * 0.3)
        h.proj.bias.fill_(0.1)
    spec = {"variant": "scalar_sigmoid", "hidden_size": d, "prenorm": "standardize", "layer": layer}
    return h, spec


def test_standardize_is_the_z_score():
    s = Standardize(3)
    s.mean.copy_(torch.tensor([1.0, 2.0, 3.0]))
    s.inv_std.copy_(torch.tensor([0.5, 1.0, 2.0]))
    out = s(torch.tensor([[3.0, 2.0, 4.0]]))
    assert torch.allclose(out, torch.tensor([[1.0, 0.0, 2.0]]))


def test_spec_round_trip_keeps_standardiser_and_layer(tmp_path):
    from prob_token.infer_readout import load_head
    h, spec = _layer_head()
    torch.save({"head": h.state_dict(), "spec": spec}, tmp_path / "prob_head_L2.pt")
    got, sp = load_head(tmp_path / "prob_head_L2.pt")
    assert got.read_layer == 2 and isinstance(got.prenorm, Standardize)
    x = torch.randn(5, 4)
    assert torch.allclose(got(x).probability, h(x).probability)


def test_final_norm_heads_are_unchanged(tmp_path):
    from prob_token.infer_readout import load_head
    h = ScalarSigmoidHead(4)
    torch.save({"head": h.state_dict(), "spec": {"variant": "scalar_sigmoid", "hidden_size": 4}},
               tmp_path / "prob_head.pt")
    got, _ = load_head(tmp_path / "prob_head.pt")
    assert got.read_layer is None and isinstance(got.prenorm, torch.nn.LayerNorm)
    assert head_layer({}) is None
    with pytest.raises(ValueError):
        head_layer({"layer": 0})
    with pytest.raises(ValueError):
        build_from_spec({"variant": "scalar_sigmoid", "hidden_size": 4, "prenorm": "rms"})


# --------------------------------------------------------------- fake model

class _Tok:
    def __call__(self, texts, return_tensors=None, padding=None,
                 truncation=None, return_offsets_mapping=False):
        width = max(len(t) for t in texts)
        ids = [[ord(c) for c in t] + [0] * (width - len(t)) for t in texts]
        mask = [[1] * len(t) + [0] * (width - len(t)) for t in texts]
        offs = [[(i, i + 1) for i in range(len(t))] + [(0, 0)] * (width - len(t)) for t in texts]
        out = {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor(offs)
        return out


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
        self.norm = torch.nn.Identity()

    def forward(self, input_ids=None, attention_mask=None):
        pos = torch.arange(input_ids.shape[1], dtype=torch.float32)
        x = pos.reshape(1, -1, 1).expand(input_ids.shape[0], -1, 2).contiguous()
        for lyr in self.layers:
            x = lyr(x)[0]
        return type("R", (), {"last_hidden_state": -x})()


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Base()
        self.p = torch.nn.Parameter(torch.zeros(1))


class _Probe(torch.nn.Module):
    """Returns the first channel of its input as the 'probability'."""
    def __init__(self, layer):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.read_layer = layer

    def forward(self, h, sample=False):
        return type("R", (), {"probability": h[..., 0]})()


@pytest.mark.parametrize("layer,want", [(None, -602.0), (3, -602.0), (1, 102.0), (2, 302.0)])
def test_read_probabilities_reads_the_heads_layer(layer, want):
    from prob_token.infer_readout import read_probabilities
    m = _Model()
    got = read_probabilities(m, _Tok(), ["ab"], ["xM"], ord("M"), _Probe(layer), batch_size=1)
    # marker at 3 of "abxM", read at t-1 = 2: layer k adds 100*(1..k); final negated
    assert got[0] == pytest.approx(want)
    assert all(not lyr._forward_hooks for lyr in m.model.layers)


def test_read_probabilities_head_layer_and_dump_together():
    from prob_token.infer_readout import read_probabilities
    dump = []
    got = read_probabilities(_Model(), _Tok(), ["ab"], ["xM"], ord("M"), _Probe(2),
                             batch_size=1, dump_layers=(1, 3), dump=dump)
    assert got[0] == pytest.approx(302.0)
    assert float(dump[0][0, 0]) == pytest.approx(102.0)
    assert float(dump[0][1, 0]) == pytest.approx(-602.0)


def test_read_probabilities_refuses_a_layer_past_the_model():
    from prob_token.infer_readout import read_probabilities
    with pytest.raises(ValueError):
        read_probabilities(_Model(), _Tok(), ["ab"], ["xM"], ord("M"), _Probe(4), batch_size=1)


def test_worker_hooks_the_heads_layer():
    m = _Model()
    name, mod = vm.readout_module(m, 2)
    assert name == "model.layers.1" and mod is m.model.layers[1]
    assert vm.readout_module(m, 3)[0] == "model.norm"        # last layer: the final norm
    assert vm.readout_module(m, None)[0] == "model.norm"
    with pytest.raises(RuntimeError):
        vm.readout_module(m, 4)


def test_refit_runs_on_a_standardised_head():
    h, _ = _layer_head(d=6)
    r = pt_refit.OnPolicyRefit(h, folds=2, lambdas=(1e-2, 1.0))
    g = torch.Generator().manual_seed(1)
    H = torch.randn(40, 6, generator=g) * 50 + 10      # an unnormalised residual stream
    o = torch.sigmoid(h.double()(H.double(), sample=False).probability)
    # the prior logit is the head's own logit on the standardised state
    z = (H.double() - h.prenorm.mean.double()) * h.prenorm.inv_std.double()
    want = z @ h.proj.weight.double().reshape(-1) + float(h.proj.bias)
    assert torch.allclose(r.predict_logit(H), want.clamp(-8, 8), atol=1e-6)
    p, info = r.step(H, torch.rand(40, generator=g), torch.arange(40) // 4)
    assert p.shape == (40,) and torch.isfinite(p).all() and o is not None
    out = r.write_head(h, None)
    assert isinstance(out.prenorm, Standardize)


def test_actor_readout_refuses_a_layer_head(tmp_path):
    ar = pytest.importorskip("prob_token.actor_readout")
    h, spec = _layer_head()
    torch.save({"head": h.state_dict(), "spec": spec}, tmp_path / "prob_head.pt")
    with pytest.raises(ValueError, match="layer"):
        ar._load_head(tmp_path, "cpu", torch.float32)


def test_export_writes_a_loadable_head_that_reproduces_its_fit(tmp_path):
    from prob_token.infer_readout import load_head
    d, layers = 6, [2, 4]
    g = torch.Generator().manual_seed(3)
    w = torch.randn(d, generator=g)
    X = torch.randn(240, len(layers), 3, d, generator=g) * 7 + 3
    y = torch.sigmoid((X[:, 0, 0] - 3) / 7 @ w)
    meta = [{"cluster_id": f"c{i // 3}", "p_before": 0.5, "p_after": float(y[i]), "own": 0.5}
            for i in range(240)]
    torch.save({"layers": layers, "pools": ("at", "last8", "resp"),
                "train": {"X": X.half(), "meta": meta, "skipped": 0},
                "test": {"X": X[:5].half(), "meta": meta[:5], "skipped": 0}}, tmp_path / "f.pt")
    out = tmp_path / "m" / "prob_head_L2.pt"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "head_probe_study.py"), "export",
                        "--features", str(tmp_path / "f.pt"), "--layer", "2",
                        "--out", str(out), "--threads", "1"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    head, spec = load_head(out)
    assert spec["layer"] == 2 and spec["prenorm"] == "standardize" and head.read_layer == 2
    p = head(X[:, 0, 0].half().float(), sample=False).probability.reshape(-1)
    assert float(((p - y) ** 2).mean()) < 0.01           # it learnt the layer-2 signal
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "head_probe_study.py"), "export",
                        "--features", str(tmp_path / "f.pt"), "--layer", "3",
                        "--out", str(tmp_path / "x.pt")], capture_output=True, text=True)
    assert r.returncode == 1


def test_launcher_export_layer_is_guarded():
    s = (ROOT / "pythia" / "slurm_head_probe_study.sh").read_text()
    assert 'prob_head_L${EXPORT_LAYER}${_PSUF}.pt' in s and 'pt_push "${MODEL_REL}/${_HF}"' in s
    assert "EXPORT_LAYER is for the SFT starting head" in s
