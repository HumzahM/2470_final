"""The learned-query readout (2026-12-14): a head whose spec says read_at
"marker" reads the state AT <|prob|>, not the one predicting it, at every
reader -- the eval, the RL worker's per-token values, its refit features,
and the probe export that writes such a head.
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from prob_token.heads import head_read_at  # noqa: E402
from prob_token.verl09_marker import _to_token_layout  # noqa: E402


def test_read_at_defaults_to_before_and_refuses_junk():
    assert head_read_at({}) == "before"
    assert head_read_at({"read_at": "marker"}) == "marker"
    with pytest.raises(ValueError):
        head_read_at({"read_at": "on"})


def test_token_layout_is_untouched_for_a_before_head():
    v = torch.arange(5.0)
    cu = torch.tensor([0, 2, 5])
    assert torch.equal(_to_token_layout(v, cu, False), v)


def test_token_layout_moves_marker_values_back_one_within_each_sequence():
    # two sequences: positions 0-2 and 3-6; values = 10*position
    v = torch.tensor([0.0, 10, 20, 30, 40, 50, 60], requires_grad=True)
    cu = torch.tensor([0, 3, 7])
    out = _to_token_layout(v, cu, True)
    # position j carries head(h[j+1]); a sequence's last keeps its own and
    # never borrows from the next sequence
    assert out.tolist() == [10, 20, 20, 40, 50, 60, 60]
    # The trainer hands token t the value at t-1. The marker sits at the end
    # of sequence 2 (position 6), so it receives out[5] = head(h[6]): its own state.
    assert out[5].item() == v[6].item()
    out[5].backward()
    assert v.grad.tolist() == [0, 0, 0, 0, 0, 0, 1]


def test_eval_reads_at_the_marker_for_a_marker_head():
    from test_infer_readout import MARKER, _head, _Model, _Tok

    from prob_token.infer_readout import read_probabilities
    model, tok = _Model(), _Tok()
    before, at = _head(), _head()
    at.read_at = "marker"
    # "bcd#": marker at completion index 3 -> sequence position 4 (prompt "a")
    p_before = read_probabilities(model, tok, ["a"], ["bcd#"], MARKER, before)[0]
    p_at = read_probabilities(model, tok, ["a"], ["bcd#"], MARKER, at)[0]
    # the same head read one position later is the same as a "before" read
    # of a sequence with one more token ahead of the marker
    p_shifted = read_probabilities(model, tok, ["a"], ["bcde#"], MARKER, before)[0]
    assert p_at != p_before
    assert p_at == pytest.approx(p_shifted)


def _blob(n=60, H=8):
    import head_probe_study as hps
    g = torch.Generator().manual_seed(0)
    X = torch.randn(n, 1, len(hps.POOLS), H, generator=g)
    y = torch.sigmoid(X[:, 0, hps.POOLS.index("on"), 0] * 2)   # only "on" carries signal
    meta = [{"cluster_id": f"c{i % 15}", "p_before": 0.5, "p_after": float(y[i]), "own": None}
            for i in range(n)]
    return {"layers": [3], "pools": hps.POOLS, "train": {"X": X.half(), "meta": meta, "skipped": 0}}


@pytest.mark.parametrize("pool,read_at", [("at", "before"), ("on", "marker")])
def test_export_writes_where_the_head_reads(tmp_path, pool, read_at):
    import head_probe_study as hps

    from prob_token.infer_readout import load_head
    feats = tmp_path / "f.pt"
    torch.save(_blob(), feats)
    out = tmp_path / "prob_head_L3.pt"
    rc = hps.main(["export", "--features", str(feats), "--layer", "3", "--pool", pool,
                   "--out", str(out), "--threads", "1"])
    assert rc == 0
    head, spec = load_head(out)
    assert spec["read_at"] == read_at and head.read_at == read_at


def test_refit_features_index_the_marker_itself():
    import types

    from prob_token import verl09_marker as vm
    H = 4
    seq = torch.tensor([1, 2, 3, 5, 6, 9])          # prompt 3 tokens, marker id 9 last
    h = torch.arange(6.0).unsqueeze(1).repeat(1, H)  # row j == j
    mb = {"prompts": torch.nested.nested_tensor([torch.tensor([1, 2, 3])], layout=torch.jagged),
          "input_ids": torch.nested.nested_tensor([seq], layout=torch.jagged)}

    class MB(dict):
        def keys(self):
            return super().keys()
    for read_at, want in (("before", 4.0), ("marker", 5.0)):
        head = types.SimpleNamespace(read_at=read_at)
        eng = types.SimpleNamespace(_pt_mid_feat=9, _pt_head=head, model_config=None)
        rows = vm._marker_features(eng, MB(mb), h, torch.tensor([0, 6]))
        assert rows.unbind()[0][0].item() == want, read_at
