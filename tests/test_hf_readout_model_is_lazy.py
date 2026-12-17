"""The HF readout model is loaded only when something reads it.

`eval_market_update.py` keeps an HF copy of the model for the NATIVE channel:
`read_probabilities` runs a forward pass over it. A baseline arm generating
under vLLM reads only the text channel, so for that case the copy is pure
cost -- and twice over, because the engine loads the same weights again on
the same card. 59 GB of gemma-4-31B-it does not fit on an 80 GB H100 twice.

It was also a hard failure, not a slow one: the label venv (vllm 0.33.0) has
no `accelerate`, so `device_map="cuda"` raised ValueError there. Jobs 323863
and 323865 died on it after staging 16 GB and 52 GB respectively.

This asserts the property on the source, because asserting it on behaviour
would mean loading an 8B model in a unit test.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

SRC = (pathlib.Path(__file__).resolve().parents[1]
       / "scripts" / "eval_market_update.py")


def _main_body() -> ast.FunctionDef:
    tree = ast.parse(SRC.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return node
    raise AssertionError("no main() in eval_market_update.py")


def test_the_load_is_guarded():
    """from_pretrained must sit inside an `if`, not at statement level."""
    main = _main_body()
    loads = [n for n in ast.walk(main)
             if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)
             and n.func.attr == "from_pretrained"
             and isinstance(n.func.value, ast.Name)
             and n.func.value.id == "AutoModelForCausalLM"]
    assert len(loads) == 1, f"expected one HF model load, found {len(loads)}"

    guarded = []
    for node in ast.walk(main):
        if isinstance(node, ast.If):
            if any(c is loads[0] for c in ast.walk(node)):
                guarded.append(node)
    assert guarded, (
        "AutoModelForCausalLM.from_pretrained runs unconditionally; a "
        "baseline arm under --backend vllm would load the weights a second "
        "time on a card that already holds them"
    )


@pytest.mark.parametrize("reader", ["a.arm", "a.backend"])
def test_the_guard_names_every_reader(reader):
    """The three things that dereference the HF model: a marker arm (the
    native readout), the hf generation backend, and the tied input channel.
    Naming the readers rather than the one skipped case makes a fourth reader
    added later fail loudly instead of finding None."""
    src = SRC.read_text()
    i = src.index("need_hf_model")
    j = src.index("\n", src.index("model = None", i))
    assert reader in src[i:j], f"{reader} is not in the guard"


def test_the_skipped_case_is_announced():
    """A run with no native channel must say so: a silent None would read as
    a native result of zero rows rather than a condition that was not run."""
    src = SRC.read_text()
    assert "no HF readout model" in src


def test_the_readout_model_reaches_the_gpu_only_at_scoring():
    """Under vLLM the readout copy waits on the CPU and moves to the card in
    _score_and_report, after the engine is freed -- co-resident, a 27B's
    second copy fit no single card (325729)."""
    src = SRC.read_text()
    score = src[src.index("def _score_and_report"):]
    score = score[:score.index("\ndef ")]
    assert 'model.to("cuda")' in score
    main = src[src.index("    need_hf_model = "):]
    main = main[:main.index("is_marker = a.arm")]
    assert 'if a.backend == "hf":' in main
    assert '.to("cuda").eval()' not in main
