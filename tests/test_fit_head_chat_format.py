"""The head is fitted on h at exactly the position the rollout reads.

--chat-format builds each sequence with prob_token.sft_dataset.encode, so
the features come from the SFT's own token sequence. Checked with a model
whose hidden state at position t IS t, so the feature reveals which
position was read.
"""

from __future__ import annotations

import importlib.util
import pathlib
import types

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = pathlib.Path("/data/lab/prob_token/models")


def _fph():
    spec = importlib.util.spec_from_file_location(
        "fit_prob_head", ROOT / "scripts/fit_prob_head.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class PositionModel(torch.nn.Module):
    """last_hidden_state[b, t, :] == t."""
    def forward(self, input_ids, attention_mask):
        b, t = input_ids.shape
        pos = torch.arange(t, dtype=torch.float32).view(1, t, 1).expand(b, t, 4)
        return types.SimpleNamespace(last_hidden_state=pos)


@pytest.mark.parametrize("name", ["Qwen3-8B", "gemma-4-26B-A4B-it"])
def test_chat_features_read_the_state_that_predicts_the_marker(name):
    tf = pytest.importorskip("transformers")
    if not (MODELS / name / "tokenizer_config.json").exists():
        pytest.skip(f"no {name}")
    from prob_token.sft_dataset import encode
    tok = tf.AutoTokenizer.from_pretrained(MODELS / name)
    tok.add_tokens(["<|prob|>"])
    mid = tok.convert_tokens_to_ids("<|prob|>")
    rows = [{"prompt": "Will it rain?", "response":
             "Thinking.\n\n<probability><|prob|></probability>",
             "target_bucket": 640, "original_probability": 0.64},
            {"prompt": "A much longer prompt " * 20, "response":
             "<probability><|prob|></probability>",
             "target_bucket": 10, "original_probability": 0.01}]
    feats, targets, skipped = _fph().extract_features_chat(
        PositionModel(), tok, rows, mid, "cpu", batch_size=2, max_len=4096)
    assert skipped == 0
    for row, f in zip(rows, feats):
        ids, _ = encode(tok, row["prompt"], row["response"])
        want = max(i for i, t in enumerate(ids) if t == mid) - 1
        assert int(f[0]) == want, "read h at the wrong position"
    assert targets.tolist() == [640, 10]


def test_the_cache_key_separates_the_two_formats(tmp_path):
    fph = _fph()
    (tmp_path / "m").mkdir()
    ex = tmp_path / "ex.jsonl"
    ex.write_text("{}\n")
    base = dict(limit=None, max_len=1, anchor_text=None, keep_dither=False)
    a = fph.features_key(types.SimpleNamespace(**base, chat_format=False),
                         tmp_path / "m", ex)
    b = fph.features_key(types.SimpleNamespace(**base, chat_format=True),
                         tmp_path / "m", ex)
    assert a != b
