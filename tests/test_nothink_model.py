"""The no-think copy renders an empty think block and reads as plain."""
import importlib.util
import json
import pathlib

import pytest

from prob_token.pt_rl_signals import answer_style, forced_suffix

ROOT = pathlib.Path(__file__).resolve().parents[1]
QWEN = pathlib.Path("/data/lab/prob_token/models/Qwen3-8B")


def _load():
    spec = importlib.util.spec_from_file_location("mk", ROOT / "scripts/make_nothink_model.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


@pytest.mark.skipif(not (QWEN / "tokenizer_config.json").exists(), reason="no Qwen3-8B tokenizer")
def test_pinned_template_turns_thinking_off(tmp_path):
    from transformers import AutoTokenizer
    src = tmp_path / "src"; src.mkdir()
    for f in ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt"):
        (src / f).write_bytes((QWEN / f).read_bytes())
    _load().main(str(src), str(tmp_path / "dst"))
    on = AutoTokenizer.from_pretrained(src)
    off = AutoTokenizer.from_pretrained(tmp_path / "dst")
    msg = [{"role": "user", "content": "hi"}]
    p_on = on.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    p_off = off.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    assert p_off == p_on + "<think>\n\n</think>\n\n"
    assert answer_style(on) == "think" and answer_style(off) == "plain"
    assert forced_suffix("so 0.6.", False, answer_style(off)) == "\n\n<probability>"


def test_pin_refuses_a_template_without_the_switch():
    with pytest.raises(SystemExit):
        _load().pin("{{ messages }}")
