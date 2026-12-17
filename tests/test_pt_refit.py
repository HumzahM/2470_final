"""On-policy head refit: KL fit, shrink to the SFT head, no leakage."""
import pytest

torch = pytest.importorskip("torch")

from prob_token import pt_refit as pr  # noqa: E402
from prob_token.heads import ScalarSigmoidHead  # noqa: E402

H = 16


def _head(seed=0):
    torch.manual_seed(seed)
    h = ScalarSigmoidHead(H)
    with torch.no_grad():
        h.proj.weight.normal_(0, 0.2)
        h.proj.bias.fill_(0.1)
    return h


def _data(n, seed, groups=8):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, H, generator=g)
    true_w = torch.linspace(-1, 1, H)
    y = torch.sigmoid(X @ true_w * 0.7)
    grp = torch.arange(n) % groups
    return X, y, grp


def test_large_lambda_stays_at_prior_small_lambda_fits():
    head = _head()
    r = pr.OnPolicyRefit(head)
    X, y, _ = _data(200, 1)
    Z, o = r.featurize(X)
    yy = y.double()
    d_big = r._fit(Z, o, yy, 1e3)
    assert float(d_big.norm()) < 1e-2 * float(r.w0.norm() + 1)
    d_small = r._fit(Z, o, yy, 1e-5)
    assert pr.kl_mean(yy, o + Z @ d_small) < pr.kl_mean(yy, o) * 0.5


def test_step_is_out_of_fold():
    """Changing one prompt's targets must not change that prompt's own p."""
    head = _head()
    X, y, g = _data(64, 2)
    r1, r2 = pr.OnPolicyRefit(head), pr.OnPolicyRefit(head)
    for r in (r1, r2):                         # same buffer history
        Xb, yb, gb = _data(128, 3)
        r.step(Xb, yb, gb + 100)
    y2 = y.clone()
    y2[g == 0] = 1 - y2[g == 0]
    p1, _ = r1.step(X, y, g)
    p2, _ = r2.step(X, y2, g)
    assert torch.allclose(p1[g == 0], p2[g == 0], atol=1e-6)
    assert not torch.allclose(p1[g != 0], p2[g != 0], atol=1e-4)


def test_saved_head_reproduces_the_fit_and_buffer_trims():
    head = _head()
    r = pr.OnPolicyRefit(head, max_rows=150)
    for s in range(4):
        X, y, g = _data(64, 10 + s)
        r.step(X, y, g + 10 * s)
    assert sum(b[0].shape[0] for b in r.buf) <= 150
    new = r.write_head(head, None)
    X, _, _ = _data(32, 99)
    Z, o = r.featurize(X)
    Zb, ob, yb, _ = r._stack(r.buf)
    d = r._fit(Zb, ob, yb, r.lam)
    want = torch.sigmoid((o + Z @ d).clamp(-8, 8))
    got = new(X.float()).probability.double()
    assert torch.allclose(got, want.clamp(1e-3, 1 - 1e-3), atol=1e-4)


def test_forced_suffix():
    from prob_token import verl09_marker as vm
    assert vm.forced_suffix("<think>a</think>\n\n<probability>", True) == ""
    assert vm.forced_suffix("<think>still going", False) == "\n</think>\n\n<probability>"
    assert vm.forced_suffix("<think>a</think>\n\nI think 0.4", False) == "<probability>"


def test_forced_suffix_without_a_think_block():
    """Llama-3.1 has no think block: never write a </think> it has no token
    for; its SFT answer is '...\\n\\n<probability><|prob|>'."""
    from prob_token import pt_rl_signals as s
    assert s.forced_suffix("I estimate 0.7", False, reasons=False) == "\n\n<probability>"
    assert s.forced_suffix("I estimate 0.7\n\n", False, reasons=False) == "<probability>"
    assert s.forced_suffix("...\n\n<probability>", True, reasons=False) == ""
    c, k = s.force_marker_text("Budget ran out mid-sentence<|eot_id|>", reasons=False)
    assert k == "budget" and "</think>" not in c
    assert c == "Budget ran out mid-sentence\n\n<probability><|prob|>"
    # the reasoning default is unchanged (Qwen3)
    c, _ = s.force_marker_text("<think>still going")
    assert c == "<think>still going\n</think>\n\n<probability><|prob|>"


def test_tokenizer_reasons_reads_the_vocab():
    from prob_token.pt_rl_signals import tokenizer_reasons

    class T:
        def __init__(self, v): self.v = v
        def get_vocab(self): return self.v
    assert tokenizer_reasons(T({"</think>": 1, "a": 2}))
    assert not tokenizer_reasons(T({"a": 2}))


def test_predict_is_the_head_the_pathwise_term_reads():
    head = _head()
    r = pr.OnPolicyRefit(head, max_rows=500)
    X, _, _ = _data(32, 5)
    assert torch.allclose(r.predict(X), head(X.float()).probability.double().reshape(-1), atol=1e-4)
    for s in range(2):
        Xs, y, g = _data(64, 20 + s)
        r.step(Xs, y, g + 10 * s)
    saved = r.write_head(head, None)         # what prob_head_pathwise_s*.pt holds
    assert torch.allclose(r.predict(X), saved(X.float()).probability.double().reshape(-1), atol=1e-4)


def test_forced_suffix_harmony():
    """gpt-oss: a forced answer closes the analysis channel and opens final,
    the way every gpt-oss SFT chain reaches the tag."""
    from prob_token import pt_rl_signals as s
    fin = "<|end|><|start|>assistant<|channel|>final<|message|>"
    assert s.forced_suffix("<|channel|>analysis<|message|>We need", False, "harmony") == fin + "<probability>"
    assert s.forced_suffix("<|channel|>analysis<|message|>done<|end|>", False, "harmony") == \
        "<|start|>assistant<|channel|>final<|message|><probability>"
    assert s.forced_suffix("a" + fin, False, "harmony") == "<probability>"
    assert s.forced_suffix("a" + fin + "0.68", False, "harmony") == "\n\n<probability>"
    assert s.forced_suffix("a" + fin + "x<probability>", True, "harmony") == ""
    c, k = s.force_marker_text("<|channel|>analysis<|message|>We need<|return|>", "harmony")
    assert k == "budget" and c.endswith(fin + "<probability><|prob|>") and "</think>" not in c
    with pytest.raises(ValueError):
        s.forced_suffix("x", False, "chatml")


_MODELS = "/data/lab/prob_token/models/verl09"


@pytest.mark.parametrize("name,style", [("Qwen3-8B-prob_marker", "think"),
                                        ("Llama-3.1-8B-Instruct-prob_marker", "plain"),
                                        ("gemma-4-26B-A4B-it-prob_marker", "plain"),
                                        ("gpt-oss-20b-prob_marker", "harmony")])
def test_answer_style_of_each_base(name, style):
    import os
    from prob_token import pt_rl_signals as s
    path = f"{_MODELS}/{name}"
    if not os.path.isdir(path):
        pytest.skip("model not on this host")
    from transformers import AutoTokenizer
    assert s.answer_style(AutoTokenizer.from_pretrained(path)) == style


def test_harmony_forced_answer_tokenizes_like_the_sft_chains():
    """The rollout appends tok(suffix) + [marker] after the sampled ids; the
    result must be the token sequence the SFT chains train on."""
    import os
    from prob_token import pt_rl_signals as s
    path = f"{_MODELS}/gpt-oss-20b-prob_marker"
    if not os.path.isdir(path):
        pytest.skip("model not on this host")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    head = "<|channel|>analysis<|message|>We need to estimate the price."
    ids = tok(head, add_special_tokens=False)["input_ids"]
    suf = s.forced_suffix(head, False, s.answer_style(tok))
    mid = tok.convert_tokens_to_ids("<|prob|>")
    got = ids + tok(suf, add_special_tokens=False)["input_ids"] + [mid]
    want = tok(head + "<|end|><|start|>assistant<|channel|>final<|message|><probability><|prob|>",
               add_special_tokens=False)["input_ids"]
    assert got == want


def test_layer_readout_finds_gemma_language_model_layers():
    """infer_readout's layer hook: gemma-4 keeps its decoder layers under
    model.model.language_model, not model.model."""
    import torch
    from prob_token import infer_readout as ir
    import inspect
    src = inspect.getsource(ir)
    assert 'getattr(base_, "language_model", None), "layers"' in src
    from prob_token.verl09_marker import find_decoder_layers

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = LM()
            self.vision_tower = torch.nn.Module()
            self.vision_tower.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

    m = torch.nn.Module(); m.model = Outer()
    name, layers = find_decoder_layers(m)
    assert name == "model.language_model.layers" and len(layers) == 3
