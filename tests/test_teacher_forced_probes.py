"""One masked forward reads every probe exactly as a separate prefix+suffix run."""
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from prob_token import verl09_marker as vm  # noqa: E402

NL, MARK = 7, 9
SUFFIX = [11, 12]


class _Head(torch.nn.Module):
    def __init__(self, h):
        super().__init__()
        self.w = torch.nn.Linear(h, 1)

    def forward(self, x, sample=False):
        return types.SimpleNamespace(probability=torch.sigmoid(self.w(x)))


def _engine():
    cfg = transformers.Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    eng = types.SimpleNamespace(module=model, _pt_head=_Head(32), _pt_tok=object(),
                                _pt_suffix=SUFFIX, _pt_bounds={NL}, _pt_mid=MARK, _pt_hidden=None)

    def hook(_m, _i, out):
        eng._pt_hidden = out.detach()
    model.model.norm.register_forward_hook(hook)
    return eng


def _direct(eng, prefix):
    eng.module(input_ids=torch.tensor([prefix + SUFFIX]), use_cache=False)
    return float(eng._pt_head(eng._pt_hidden[0, -1]).probability)


def test_masked_probes_equal_separate_runs():
    eng = _engine()
    prompt = [1, 2, 3, 4]
    resp = [5, NL, 6, 8, NL, 10, 13, MARK, 14]
    seq = prompt + resp
    nt = torch.nested.nested_tensor([torch.tensor(seq)], layout=torch.jagged)
    pr = torch.nested.nested_tensor([torch.tensor(prompt)], layout=torch.jagged)
    mb = {"input_ids": nt, "prompts": pr}      # the keys the pass reads
    with torch.no_grad():
        out = vm._teacher_forced_probes(eng, mb).values()
    # segment starts 0, 2, 5 (after each newline, before the marker at 7)
    P = len(prompt)
    for s in (0, 2, 5):
        anchor = P + s - 1
        with torch.no_grad():
            want = _direct(eng, seq[: anchor + 1])
        assert float(out[anchor]) == pytest.approx(want, abs=2e-5)
    finite = torch.isfinite(out).nonzero().flatten().tolist()
    assert finite == [P - 1, P + 1, P + 4]
