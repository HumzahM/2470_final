"""The binary prompt is upstream's, and the two arms differ in one sentence.

``src/data/binary.py`` copies ``format_forecasting_prompt_binary`` rather than
importing it; when the upstream checkout is present this compares the two
byte for byte, so a drift fails here instead of silently changing the task.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from data.binary import (
    BASELINE_BINARY_FORMAT_INSTRUCTION,
    MARKER_BINARY_FORMAT_INSTRUCTION,
    arm_prompt,
    format_binary_prompt,
)

UPSTREAM = (
    Path(__file__).resolve().parent.parent
    / "upstream/scaling-forecasting-training/libraries/verl/examples"
    / "data_preprocess/forecasting/prompt_utils.py"
)

CASES = [
    ("Will X happen by 2027?", "Some background.", "Resolves YES if X.", "2026-01-01"),
    ("Will Y occur?", "", "Criteria only.", ""),
    ("Unicode — “quotes” and 50% signs?", "bg\nwith\nnewlines", "rc", "2025-12-31"),
]


@pytest.fixture(scope="module")
def upstream_module():
    if not UPSTREAM.exists():
        pytest.skip(f"upstream not checked out at {UPSTREAM}")
    spec = importlib.util.spec_from_file_location("_pu", UPSTREAM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("case", CASES)
def test_binary_prompt_matches_upstream(upstream_module, case):
    assert format_binary_prompt(*case) == upstream_module.format_forecasting_prompt_binary(*case)


@pytest.mark.parametrize("case", CASES)
def test_the_arms_differ_in_exactly_the_format_sentence(case):
    base = format_binary_prompt(*case)
    marker = arm_prompt(base, "prob_marker")
    assert arm_prompt(base, "baseline") == base
    assert base.count(BASELINE_BINARY_FORMAT_INSTRUCTION) == 1
    assert marker == base.replace(BASELINE_BINARY_FORMAT_INSTRUCTION, MARKER_BINARY_FORMAT_INSTRUCTION)
    assert marker.count("<|prob|>") == 1


def test_a_prompt_without_the_sentence_is_refused():
    with pytest.raises(ValueError):
        arm_prompt("no format sentence here", "prob_marker")
    with pytest.raises(ValueError):
        arm_prompt(format_binary_prompt(*CASES[0]), "prob_bucket")
