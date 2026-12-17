"""The 0.9.1 marker-arm readout reads what the eval reads, and rewards like it.

verl is not installed in the local venv, so the two patches themselves are
exercised on the cluster (the canary's log must show marker/emit_rate, which
the launcher enforces). What is pinned here is everything that decides WHICH
number becomes the reward: the position, the final-norm module, and the rule.
"""

import torch

from prob_token import verl09_marker as vm
from prob_token.gold_reward import UNPARSED_PENALTY, compute_score, gold_kl
from prob_token.heads import build_head


def test_inert_without_the_env(monkeypatch):
    monkeypatch.delenv(vm.ENV, raising=False)
    assert not vm.enabled()


def test_last_marker_index():
    assert vm.last_marker_index([5, 9, 7, 9, 3], 9) == 3
    assert vm.last_marker_index([5, 7, 3], 9) is None


def _response_from_nested(values, seq_lens, resp_lens):
    """verl.workers.utils.padding.response_from_nested's slicing rule, 0.9.1:
    values[seq_offset - resp_len - 1 : seq_offset - 1] per row."""
    out, off = [], 0
    for L, r in zip(seq_lens, resp_lens):
        off += L
        out.append(values[off - r - 1: off - 1])
    return out


def test_per_position_values_land_on_the_state_predicting_the_marker():
    """prob_head[i] = head(h_i). After the trainer's response slicing, the
    value at the marker's response index must be head(h at marker - 1) --
    the position fit_prob_head fits and infer_readout reads."""
    MARK = 9
    prompt = [1, 2, 3, 4]
    resp_a = [5, 6, MARK, 7]          # marker at full position 6
    resp_b = [8, MARK, 2]             # marker at full position 5
    seqs = [prompt + resp_a, prompt + resp_b]
    # value at each full position = that position's index (stand-in for head(h_i))
    values = torch.cat([torch.arange(len(s), dtype=torch.float32) for s in seqs])
    sliced = _response_from_nested(values, [len(s) for s in seqs],
                                   [len(resp_a), len(resp_b)])
    for s, resp, vals in zip(seqs, [resp_a, resp_b], sliced):
        j = vm.last_marker_index(resp, MARK)
        full_pos = len(prompt) + j
        assert float(vals[j]) == full_pos - 1


class _Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.merger = torch.nn.Module()
        self.merger.norm = torch.nn.LayerNorm(4)


class _LM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].norm = torch.nn.LayerNorm(4)
        self.norm = torch.nn.LayerNorm(4)


def test_final_norm_is_the_language_models_not_a_shorter_vision_one():
    m = torch.nn.Module()
    m.model = torch.nn.Module()
    m.model.visual = _Tower()            # model.visual.merger.norm (shorter)
    m.model.language_model = _LM()       # model.language_model.norm
    name, mod = vm.find_final_norm(m)
    assert name == "model.language_model.norm"
    assert mod is m.model.language_model.norm


def test_final_norm_plain_causal_lm():
    m = torch.nn.Module()
    m.model = _LM()
    assert vm.find_final_norm(m)[0] == "model.norm"


def test_marker_score_matches_the_eval_rule():
    s, kl, ok = vm.marker_score(0.7, 0.8, 0.5)
    assert ok == 1.0 and s == -gold_kl(0.8, 0.7) and kl == gold_kl(0.8, 0.7)
    s, kl, ok = vm.marker_score(None, 0.8, 0.5)
    assert ok == 0.0 and kl == gold_kl(0.8, 0.5)
    assert s == -gold_kl(0.8, 0.5) - UNPARSED_PENALTY


def test_head_reward_equals_text_reward_when_they_agree():
    """Same p from the head as the text parses to -> same reward, so the arms
    are scored by one rule and differ only in the channel."""
    text = compute_score(solution_str="<probability>0.62</probability>",
                         extra_info={"p_after": 0.8, "p_before": 0.5})
    assert text["p_after"] == 0.8 and text["p_before"] == 0.5
    s, _, _ = vm.marker_score(0.62, 0.8, 0.5)
    assert abs(s - text["score"]) < 1e-12


def test_unparsed_text_reward_carries_the_targets_too():
    r = compute_score(solution_str="no number", extra_info={"p_after": 0.3, "p_before": 0.4})
    assert r["p_after"] == 0.3 and r["p_before"] == 0.4


def test_head_on_all_positions_equals_head_on_one():
    """The worker applies the head to every position at once; the value it
    keeps must equal the eval's single-position read."""
    torch.manual_seed(0)
    head = build_head("scalar_sigmoid", 16).eval()
    h = torch.randn(10, 16)
    all_p = head(h, sample=False).probability.reshape(-1)
    one = head(h[6].unsqueeze(0), sample=False).probability.reshape(-1)[0]
    assert torch.allclose(all_p[6], one)
