"""Tests for eval_market_update's --samples (self-consistency) path.

The eval script imports torch and vllm at module scope in places, so these
tests work on the SOURCE and on the pure-python pieces rather than importing
the module -- the same approach tests/test_rl_refuses_market_knobs_off_market
takes to the launcher. Where a claim is about behaviour, the behaviour is
executed rather than asserted about in prose.
"""
import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = (ROOT / "scripts" / "eval_market_update.py").read_text()
TREE = ast.parse(SRC)


def func(name):
    for n in ast.walk(TREE):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and n.name == name:
            return n
    raise AssertionError(f"no function {name}")


def test_samples_defaults_to_one():
    """A default of 1 is what keeps every existing number reproducible."""
    for n in ast.walk(TREE):
        if (isinstance(n, ast.Call)
                and getattr(n.func, "attr", "") == "add_argument"
                and n.args and getattr(n.args[0], "value", "") == "--samples"):
            kw = {k.arg: k.value for k in n.keywords}
            assert kw["default"].value == 1
            assert kw["type"].id == "int"
            return
    raise AssertionError("--samples is not declared")


def test_sampling_params_uses_the_flag_not_a_literal_one():
    """SamplingParams(n=1, ...) was hardcoded; if it stays hardcoded the flag
    is accepted and silently ignored, which is the worst outcome -- a run
    that costs K times as much and measures the single-sample condition."""
    found = []
    for n in ast.walk(TREE):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") \
                == "SamplingParams":
            for k in n.keywords:
                if k.arg == "n":
                    found.append(ast.unparse(k.value))
    assert "a.samples" in found, f"no SamplingParams(n=a.samples): {found}"


def test_temperature_zero_with_many_samples_is_fatal():
    """At temperature 0 the K samples are identical, so the mean of K IS the
    single sample. Bumping the temperature silently would change the
    condition every other number was measured under, so this must be a
    refusal, not a correction."""
    assert "--samples > 1 needs --temperature > 0" in SRC
    i = SRC.index("--samples > 1 needs --temperature > 0")
    guard = SRC[SRC.rindex("if ", 0, i):i]
    assert "a.samples > 1" in guard and "a.temperature <= 0" in guard
    # and it returns rather than falling through
    after = SRC[i:i + 400]
    assert "return 1" in after


def test_completions_still_takes_only_the_first_sample():
    """Every existing metric reads `completions`. If --samples changed which
    string lands there, a --samples 8 run would not be comparable to the
    --samples 1 runs already in notes/."""
    assert "completions = [o.outputs[0].text for o in outs]" in SRC


def test_truncation_count_also_reads_the_first_sample():
    """Otherwise the truncated count and the completions disagree about
    which generation they describe."""
    assert 'if o.outputs[0].finish_reason == "length")' in SRC


def test_p_samples_is_absent_when_not_sampling():
    """A row without the key is distinguishable from a row whose samples all
    failed to parse; a default of [] would conflate them."""
    assert '**({"p_samples": sample_probs[i]}' in SRC
    assert "if sample_probs is not None else {}" in SRC


def test_score_and_report_takes_sample_probs_with_a_default():
    """The --from-completions and HF call sites pass 12 positional args and
    must keep working untouched."""
    f = func("_score_and_report")
    names = [a.arg for a in f.args.args]
    assert names[-1] == "sample_probs"
    assert len(f.args.defaults) >= 1
    assert f.args.defaults[-1].value is None


def test_only_the_vllm_call_site_passes_sample_probs():
    assert SRC.count("sample_probs=sample_probs") == 1


# --------------------------------------------------- the aggregation itself
# The averaging is done by the analysis, not the eval, so what has to be
# pinned here is that the sidecar carries enough to do it: the Nones.

def test_nones_are_preserved_in_the_parsed_sample_list():
    """`[parse_text(s.text) for s in o.outputs]` keeps a None per failed
    sample. A comprehension that filtered them would silently average a
    different number of draws per row."""
    i = SRC.index("sample_probs = [[parse_text")
    expr = SRC[i:SRC.index("\n", SRC.index("for o in outs]", i))]
    assert "if" not in expr, f"the sample comprehension filters: {expr}"


def test_mean_of_k_shrinks_a_disagreeing_update_and_not_an_agreeing_one():
    """The property the whole experiment rests on, as arithmetic.

    Self-consistency is not a global scaling: it shrinks the update only
    where the samples disagree. Two rows with the same mean |update| but
    different agreement must come out differently -- which is exactly what a
    single fitted lambda cannot do."""
    def mean_of(p0, samples):
        vals = [v for v in samples if v is not None]
        return sum(vals) / len(vals)

    p0 = 0.40
    agree = [0.50, 0.50, 0.49, 0.51]          # consistent +0.10
    disagree = [0.50, 0.30, 0.52, 0.28]       # same mean |move|, no consensus
    assert abs(mean_of(p0, agree) - p0) == pytest.approx(0.10, abs=1e-9)
    assert abs(mean_of(p0, disagree) - p0) == pytest.approx(0.00, abs=1e-9)
    # a single lambda applied to the FIRST sample cannot separate them: the
    # first sample is 0.50 in both cases
    assert agree[0] == disagree[0]


def test_mean_of_k_ignores_unparsed_samples_without_biasing_toward_the_prior():
    """A failed sample must not be read as 'no update'."""
    def mean_of(samples):
        vals = [v for v in samples if v is not None]
        return sum(vals) / len(vals) if vals else None

    assert mean_of([0.7, None, 0.7, None]) == pytest.approx(0.7)
    assert mean_of([None, None]) is None
