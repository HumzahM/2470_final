"""The readout's blocked gpt-oss attention is the eager attention, exactly."""
import pytest
import torch


def test_blocked_sink_attention_matches_eager(monkeypatch):
    mg = pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")
    from prob_token import infer_readout as ir

    class M(torch.nn.Module):
        num_key_value_groups = 2

        def __init__(self):
            super().__init__()
            self.sinks = torch.nn.Parameter(torch.randn(4))

    torch.manual_seed(0)
    m = M().eval()
    b, L, d = 2, 37, 8
    q = torch.randn(b, 4, L, d, dtype=torch.float64)
    k = torch.randn(b, 2, L, d, dtype=torch.float64)
    v = torch.randn(b, 2, L, d, dtype=torch.float64)
    m.sinks.data = m.sinks.data.double()
    causal = torch.full((L, L), float("-inf"), dtype=torch.float64).triu(1)
    mask = causal.expand(b, 1, L, L).clone()
    mask[1, :, :, :5] = float("-inf")             # left padding on row 1
    mask[1, :, :5, 0] = 0.0                       # keep pad rows finite
    want, _ = mg.eager_attention_forward(m, q, k, v, mask, 0.3)
    monkeypatch.setattr(ir, "ATTN_BLOCK_BYTES", b * 4 * L * 8 * 7)   # 7-query blocks
    got, w = ir.chunked_sink_attention(mg.eager_attention_forward)(m, q, k, v, mask, 0.3)
    assert w is None and got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-12)


def test_swap_is_scoped_to_gpt_oss_and_restored():
    mg = pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")
    from prob_token import infer_readout as ir
    orig = mg.eager_attention_forward

    class C:
        model_type = "gpt_oss"

    class Mo:
        config = C()

    with ir._gpt_oss_chunked_attention(Mo()):
        assert mg.eager_attention_forward is not orig
    assert mg.eager_attention_forward is orig

    class Q:
        config = type("c", (), {"model_type": "qwen3"})()

    with ir._gpt_oss_chunked_attention(Q()):
        assert mg.eager_attention_forward is orig
