"""The SFT head loss: the pathwise term inside VeRL's SFT trainer.

Without it the marker arm's SFT gives the head no gradient at all (token CE
never reaches it), so the backbone is never asked to make its number right.
These pin the target's placement (the state that PREDICTS <|prob|>, as the
rollout reads it), its alignment with the build's jsonl, and the loss."""

from __future__ import annotations

import json
import math
import os
import pathlib

import pytest
import torch

from prob_token.sft_dataset import head_target_row

ROOT = pathlib.Path(__file__).resolve().parents[1]
MARK = 99


def test_target_sits_on_the_last_trained_marker():
    ids = [1, MARK, 2, 3, MARK, 4]            # a marker in the prompt is ignored
    mask = [0, 0, 1, 1, 1, 1]
    row = head_target_row(ids, mask, MARK, 0.73)
    assert row.shape == (6,) and float(row[4]) == pytest.approx(1.73)
    assert float(row.sum()) == pytest.approx(1.73)


def test_target_refuses_a_chain_without_a_trained_marker():
    with pytest.raises(ValueError, match="no trained"):
        head_target_row([1, MARK, 2], [0, 0, 1], MARK, 0.5)
    with pytest.raises(ValueError, match="not a probability"):
        head_target_row([1, MARK], [0, 1], MARK, 1.5)


@pytest.fixture(scope="module")
def tok():
    tf = pytest.importorskip("transformers")
    d = pathlib.Path("/data/lab/prob_token/models/Qwen3-8B")
    if not (d / "tokenizer_config.json").exists():
        pytest.skip(f"no {d}")
    t = tf.AutoTokenizer.from_pretrained(d)
    t.add_tokens(["<|prob|>"])
    return t


def _write(tmp_path, rows, side=None):
    import pandas as pd
    p = tmp_path / "sft_prob_marker.parquet"
    pd.DataFrame([{"prompt": r["prompt"], "response": r["response"]} for r in rows]).to_parquet(p)
    with open(tmp_path / "sft_prob_marker.jsonl", "w") as f:
        for r in (side if side is not None else rows):
            f.write(json.dumps(r) + "\n")
    return str(p)


ROWS = [{"prompt": "q one", "response": "think a <|prob|> end", "p_after": "0.73", "target": "0.6"},
        {"prompt": "q two", "response": "think b <|prob|> end", "p_after": "0.10", "target": "0.2"}]


def test_dataset_carries_the_rows_target(tmp_path, tok):
    from prob_token.sft_dataset import InferenceAlignedSFTDataset
    ds = InferenceAlignedSFTDataset(_write(tmp_path, ROWS), tok, {"pt_head_target": "p_after"})
    mark = tok.convert_tokens_to_ids("<|prob|>")
    for i, want in enumerate((0.73, 0.10)):
        it = ds[i]
        j = it["input_ids"].tolist().index(mark)
        assert float(it["pt_target"][j]) == pytest.approx(1 + want)
        assert it["pt_target"].shape == it["input_ids"].shape
    plain = InferenceAlignedSFTDataset(_write(tmp_path, ROWS), tok, {})
    assert "pt_target" not in plain[0]


def test_dataset_refuses_a_misaligned_jsonl(tmp_path, tok):
    from prob_token.sft_dataset import InferenceAlignedSFTDataset
    with pytest.raises(ValueError, match="not parquet row"):
        InferenceAlignedSFTDataset(_write(tmp_path, ROWS, side=ROWS[::-1]), tok,
                                   {"pt_head_target": "p_after"})


def _batch(lens, marks, ps, hp_vals):
    """Jagged head_p / pt_target over whole sequences, as the engine sees them."""
    tg = []
    for n, m, p in zip(lens, marks, ps):
        r = torch.zeros(n)
        r[m] = 1 + p
        tg.append(r)
    hp = [torch.tensor(v, requires_grad=True) for v in hp_vals]
    nt = torch.nested.as_nested_tensor([h for h in hp], layout=torch.jagged)
    data = {"pt_target": torch.nested.as_nested_tensor(tg, layout=torch.jagged),
            "dp_size": 2, "batch_num_tokens": 40}
    return {"pt_head_p": nt}, data, hp


def _dict_data(data):
    return data


def test_loss_reads_the_state_that_predicts_the_marker():
    from prob_token.pt_rl_signals import bernoulli_kl, soft_clip
    from prob_token.verl09_marker import _sft_pathwise_loss
    out, data, hp = _batch([5, 4], [3, 2], [0.8, 0.2],
                           [[0.5, 0.5, 0.3, 0.9, 0.5], [0.5, 0.6, 0.5, 0.5]])
    loss, n, kl_sum = _sft_pathwise_loss(out, _dict_data(data))
    assert n == 2
    want = (bernoulli_kl(torch.tensor([0.8, 0.2]), soft_clip(torch.tensor([0.3, 0.6]))).sum())
    assert kl_sum == pytest.approx(float(want), rel=1e-5)
    assert float(loss.detach()) == pytest.approx(float(want) / 40 * 2, rel=1e-5)
    loss.backward()
    g0, g1 = hp[0].grad, hp[1].grad
    assert torch.count_nonzero(g0) == 1 and g0[2] != 0      # marker at 3 -> state 2
    assert torch.count_nonzero(g1) == 1 and g1[1] != 0      # marker at 2 -> state 1


def test_loss_refuses_missing_or_misaligned_targets():
    from prob_token.verl09_marker import _sft_pathwise_loss
    out, data, _ = _batch([3], [2], [0.5], [[0.5, 0.5, 0.5]])
    with pytest.raises(RuntimeError, match="no pt_target"):
        _sft_pathwise_loss(out, {"dp_size": 1, "batch_num_tokens": 3})
    bad = {"pt_head_p": torch.nested.as_nested_tensor([torch.zeros(4)], layout=torch.jagged)}
    with pytest.raises(RuntimeError, match="targets for"):
        _sft_pathwise_loss(bad, _dict_data(data))


def test_launcher_guards_the_head_loss():
    s = (ROOT / "pythia" / "slurm_sft_verl09.sh").read_text()
    assert "SFT_PATHWISE_COEF needs ARM=prob_marker" in s
    assert "SFT_PATHWISE_COEF needs a VARIANT suffix" in s
    assert "PT_SFT_PATHWISE=1" in s and "PT_PATHWISE_NORM=token" in s
    assert "model.external_lib=prob_token.verl09_marker" in s
    assert '"${AO_ARGS[@]}" "${PW_ARGS[@]}"' in s


def test_head_layer_names_the_frozen_head_file():
    """Llama-3.1-8B reads layer 28 (same ~0.89 depth as Qwen3-8B's 32); the
    file name follows HEAD_LAYER everywhere the chain passes it."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "pythia"
    sft = (root / "slurm_sft_verl09.sh").read_text()
    chain = (root / "slurm_base_chain.sh").read_text()
    assert 'prob_head_L${HEAD_LAYER}.pt}"' in sft
    assert "prob_head_L32.pt" not in sft.split('HEAD_LAYER="${HEAD_LAYER:-32}"')[1]
    body = chain.split('HF="prob_head_L${HEAD_LAYER}$([ "${READ_AT}" = marker ] && echo on).pt"')[1]
    assert "prob_head_L32" not in body
    assert 'HEAD_FILE="${HF}"' in body and 'PROB_HEAD_FILE="${HF}"' in body
    assert 'HEAD_LAYER="${HEAD_LAYER}"' in body


def test_saved_and_evaluated_templates_carry_the_event_date():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "pythia"
    assert "-m prob_token.chat_dates" in (root / "slurm_sft_verl09.sh").read_text()
    assert "-m prob_token.chat_dates" in (root / "slurm_eval_market.sh").read_text()


LLAMA_PM = "/data/lab/prob_token/models/verl09/Llama-3.1-8B-Instruct-prob_marker"


@pytest.mark.skipif(not os.path.isdir(LLAMA_PM), reason="needs the Llama marker tokenizer")
def test_llama_sft_renders_the_event_date_and_refuses_without_it(tmp_path):
    """The fold parquets dropped 'today' until 2026-12-01, so Llama's SFT saw
    its stock 26 Jul 2024 while the eval and rollout saw the event's date."""
    import pandas as pd
    from transformers import AutoTokenizer

    from prob_token.sft_dataset import InferenceAlignedSFTDataset
    tok = AutoTokenizer.from_pretrained(LLAMA_PM)
    rows = [{"prompt": "q", "response": "I estimate 0.7\n\n<probability><|prob|></probability>",
             "today": "2025-04-24"}]
    p = tmp_path / "with.parquet"
    pd.DataFrame(rows).to_parquet(p, index=False)
    text = tok.decode(InferenceAlignedSFTDataset(str(p), tok, {})[0]["input_ids"])
    assert "Today Date: 24 Apr 2025" in text and "Cutting Knowledge Date: 24 Apr 2025" in text
    assert "26 Jul 2024" not in text
    q = tmp_path / "without.parquet"
    pd.DataFrame([{k: r[k] for k in ("prompt", "response")} for r in rows]).to_parquet(q, index=False)
    with pytest.raises(ValueError, match="today"):
        InferenceAlignedSFTDataset(str(q), tok, {})


def test_base_chain_gives_the_probe_study_one_card():
    """Job 347048: the 1-GPU probe study refused the chain's 4-GPU allocation."""
    import pathlib
    t = (pathlib.Path(__file__).resolve().parents[1] / "pythia" / "slurm_base_chain.sh").read_text()
    call = t.split("slurm_head_probe_study.sh")[0].rsplit("BASE=", 1)[1]
    assert "CUDA_VISIBLE_DEVICES=0" in call and "SLURM_GPUS_ON_NODE=1" in call


def test_probe_study_stages_unless_the_model_was_built_in_job():
    """A cancelled rsync leaves config.json without a tokenizer; only
    pt_stage can judge a staged copy. In-job callers say MODEL_LOCAL=1."""
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "pythia"
    probe = (p / "slurm_head_probe_study.sh").read_text()
    assert 'if [ ! -f "${LAB}/${MODEL_REL}/config.json" ]; then\n    pt_stage' not in probe
    assert '"${MODEL_LOCAL:-0}" = 1' in probe and 'pt_stage "${MODEL_REL}"' in probe
    assert "MODEL_LOCAL=1" in (p / "slurm_base_chain.sh").read_text()
    assert "MODEL_LOCAL=1" in (p / "slurm_rl_verl09.sh").read_text()
