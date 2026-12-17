"""The SFT trains on exactly the sequence inference produces.

VeRL 0.9.1's stock dataset failed this on all three models (see
prob_token.sft_dataset): it refused both Qwens and, on gemma-4, masked the
first four tokens of every response while omitting the thought-channel
prefix the model always sees when it generates. These run the replacement on
the REAL tokenizers.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from prob_token.sft_dataset import (InferenceAlignedSFTDataset, encode,
                                    end_of_turn, inference_prompt)

MODELS = pathlib.Path("/data/lab/prob_token/models")
GOLD = pathlib.Path("/data/lab/prob_token/news_match/gold_h6_obvious_v5.jsonl")
NAMES = ("Qwen3-8B", "Llama-3.1-8B-Instruct", "gpt-oss-20b", "phi-4")
CHAIN = "The article says Musk will attend the dinner. That is a meeting."


@pytest.fixture(scope="module", params=NAMES)
def tok(request):
    tf = pytest.importorskip("transformers")
    d = MODELS / request.param
    if not (d / "tokenizer_config.json").exists():
        pytest.skip(f"no {d}")
    t = tf.AutoTokenizer.from_pretrained(d)
    t.add_tokens(["<|prob|>"])
    return t


@pytest.fixture(scope="module")
def prompt():
    if not GOLD.exists():
        pytest.skip("no gold corpus")
    from data.market_sft import render_prompt
    return render_prompt(json.loads(GOLD.open().readline()), "baseline")


@pytest.mark.parametrize("response", [
    f"<think>\n{CHAIN}\n</think>\n\n<probability>0.640</probability>",
    f"{CHAIN}\n\n<probability>0.640</probability>",
    f"{CHAIN}\n\n<probability><|prob|></probability>",
])
def test_the_trained_sequence_is_prompt_then_exactly_the_response(
        tok, prompt, response):
    ids, mask = encode(tok, prompt, response)
    p_ids = tok(inference_prompt(tok, prompt),
                add_special_tokens=False)["input_ids"]
    n = len(p_ids)
    assert ids[:n] == p_ids, "the prompt differs from the inference prompt"
    assert mask[:n] == [0] * n and set(mask[n:]) == {1}, \
        "the loss mask does not start exactly where generation starts"
    trained = tok.decode(ids[n:], skip_special_tokens=False)
    assert trained == response + end_of_turn(tok), (
        "the trained text is not the generated text plus end-of-turn -- the "
        "stock dataset lost 'The article says Musk' here on gemma-4")


def test_the_marker_is_trained_exactly_once(tok, prompt):
    ids, mask = encode(tok, prompt, f"{CHAIN}\n<probability><|prob|></probability>")
    mid = tok.convert_tokens_to_ids("<|prob|>")
    assert sum(1 for i, m in zip(ids, mask) if i == mid and m) == 1


def test_the_end_of_turn_is_one_stop_token(tok):
    end = end_of_turn(tok)
    assert len(tok(end, add_special_tokens=False)["input_ids"]) == 1
    assert end in {"<|im_end|>", "<|eot_id|>", "<|return|>"}, end


def test_the_dataset_class_reads_parquet_and_matches_encode(tok, prompt, tmp_path):
    pd = pytest.importorskip("pandas")
    r = f"{CHAIN}\n\n<probability>0.640</probability>"
    pd.DataFrame([{"prompt": prompt, "response": r, "today": "2025-06-01"}]).to_parquet(tmp_path / "x.parquet")
    ds = InferenceAlignedSFTDataset(str(tmp_path / "x.parquet"), tok,
                                    {"pad_mode": "no_padding", "max_length": 16384})
    item = ds[0]
    ids, mask = encode(tok, prompt, r, today="2025-06-01")
    assert item["input_ids"].tolist() == ids
    assert item["loss_mask"].tolist() == mask
    assert item["position_ids"].tolist() == list(range(len(ids)))


def test_truncation_is_refused_because_it_cuts_the_answer(tok, tmp_path):
    pd = pytest.importorskip("pandas")
    pd.DataFrame([{"prompt": "p", "response": "r"}]).to_parquet(tmp_path / "x.parquet")
    with pytest.raises(ValueError, match="truncation"):
        InferenceAlignedSFTDataset(str(tmp_path / "x.parquet"), tok,
                                   {"pad_mode": "no_padding", "truncation": "right"})


@pytest.mark.parametrize("response", [
    f"<think>\n{CHAIN}\n</think>\n\n<probability><|prob|></probability>",
    f"{CHAIN}\n\n<probability><|prob|></probability>",
])
def test_answer_only_trains_the_span_and_end_and_nothing_of_the_reasoning(
        tok, prompt, response):
    """Minimal SFT: same token ids as the full SFT, loss only from the answer
    span on -- so the reasoning stays the model's own and only the channel is
    taught."""
    full_ids, _ = encode(tok, prompt, response)
    ids, mask = encode(tok, prompt, response, answer_only=True)
    assert ids == full_ids, "answer_only must not change the tokens"
    trained = tok.decode([t for t, m in zip(ids, mask) if m],
                         skip_special_tokens=False)
    span = response[response.rfind("<probability>"):]
    assert trained.strip().startswith(span.strip()[:5]) or span in trained
    assert trained.endswith(end_of_turn(tok))
    assert CHAIN not in trained and "article" not in trained
    marker = tok.convert_tokens_to_ids("<|prob|>")
    assert sum(1 for t, m in zip(ids, mask) if m and t == marker) == 1


def test_answer_only_refuses_a_response_with_no_span(tok, prompt):
    with pytest.raises(ValueError):
        encode(tok, prompt, CHAIN, answer_only=True)


@pytest.mark.parametrize("response", [
    f"<think>\n{CHAIN}\n</think>\n\n<probability><|prob|></probability>",
    f"{CHAIN}\n\n<probability><|prob|></probability>",
])
def test_marker_only_trains_the_marker_and_close_tag_only(tok, prompt, response):
    """The minimal design's pt SFT: loss on <|prob|></probability> and nothing
    else -- not the reasoning, not <probability>, not the end of turn."""
    full_ids, _ = encode(tok, prompt, response)
    ids, mask = encode(tok, prompt, response, marker_only=True)
    assert ids == full_ids, "marker_only must not change the tokens"
    trained = tok.decode([t for t, m in zip(ids, mask) if m], skip_special_tokens=False)
    assert "<|prob|>" in trained and "</probability>" in trained
    assert "<probability>" not in trained.replace("</probability>", "")
    assert end_of_turn(tok).strip() not in trained
    assert CHAIN not in trained and "article" not in trained
    marker = tok.convert_tokens_to_ids("<|prob|>")
    assert sum(1 for t, m in zip(ids, mask) if m and t == marker) == 1
    # the first trained token is the marker: nothing before it carries loss
    first = next(i for i, m in enumerate(mask) if m)
    assert ids[first] == marker


def test_marker_only_refuses_a_text_answer(tok, prompt):
    with pytest.raises(ValueError):
        encode(tok, prompt, f"{CHAIN}\n\n<probability>0.42</probability>", marker_only=True)
    with pytest.raises(ValueError):
        encode(tok, prompt, f"{CHAIN}\n\n<probability><|prob|></probability>",
               answer_only=True, marker_only=True)
