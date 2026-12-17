"""The forecasting questions' split and loader (data.binary).

The split is the leak guard: an evaluation question must be asked after every
training outcome is known, so a question asked before the val start that
resolves after it is purged rather than scored.
"""
from __future__ import annotations

import json

import pytest

from data.binary import MarketQuestion, arm_prompt, load_markets, split_of

V, T = "2025-09-01", "2026-01-01"


def q(open_, close, outcome=1, day1=0.4, **kw):
    base = dict(venue="kalshi", id="KXTEST", title="Will X happen?", rules="Resolves YES if X.",
                open=open_, close=close, outcome=outcome, day1=day1)
    base.update(kw)
    return MarketQuestion(**base)


@pytest.mark.parametrize("open_,close,want", [
    ("2025-01-01T00:00:00", "2025-08-31T23:00:00", "train"),
    ("2025-09-01T00:00:00", "2025-12-31T00:00:00", "val"),     # asked 09-02
    ("2025-08-31T00:00:00", "2025-12-31T00:00:00", "val"),     # asked exactly at the val start
    ("2025-10-01T00:00:00", "2026-03-01T00:00:00", "test"),
    ("2025-08-01T00:00:00", "2026-03-01T00:00:00", None),      # asked before train outcomes were known
    ("2025-08-01T00:00:00", "2025-10-01T00:00:00", None),
])
def test_split_by_resolution_with_a_purge(open_, close, want):
    assert split_of(q(open_, close), V, T) == want


def test_no_evaluation_question_is_asked_before_a_training_outcome():
    qs = [q(f"2025-{m:02d}-15T00:00:00", f"{y}-{n:02d}-10T00:00:00")
          for m in range(1, 13) for y, n in ((2025, 12), (2026, 6)) if f"2025-{m:02d}" < f"{y}-{n:02d}"]
    train_last = max((x.close[:10] for x in qs if split_of(x, V, T) == "train"), default="")
    for x in qs:
        if split_of(x, V, T) in ("val", "test"):
            assert x.forecast_date >= V > train_last


def test_the_prompt_is_dated_the_forecast_date_and_takes_both_arms():
    x = q("2025-10-01T13:00:00", "2026-03-01T00:00:00")
    assert x.forecast_date == "2025-10-02"
    p = x.prompt()
    assert "Question Start Date: 2025-10-02" in p and "Resolves YES if X." in p
    assert arm_prompt(p, "prob_marker").count("<|prob|>") == 1


def _write(tmp_path, **over):
    row = dict(venue="polymarket", id="1", title="t", rules="r", open="2025-10-01T00:00:00",
               close="2026-02-01T00:00:00", outcome=0, day1=0.2)
    row.update(over)
    f = tmp_path / "m.jsonl"
    f.write_text(json.dumps(row) + "\n")
    return str(f)


def test_the_loader_accepts_a_clean_row(tmp_path):
    (x,) = load_markets(_write(tmp_path))
    assert x.outcome == 0 and x.day1 == 0.2


@pytest.mark.parametrize("over", [
    {"outcome": 2}, {"day1": 1.5},
    {"close": "2025-10-02T00:00:00"},   # closes on its own forecast date
])
def test_the_loader_refuses_unscoreable_rows(tmp_path, over):
    with pytest.raises(ValueError):
        load_markets(_write(tmp_path, **over))


def test_the_module_imports_without_pandas():
    """The label venv (sampler, eval) has no pandas; build_prompt imports this
    module for every forecasting row. Job 354663 died on that import."""
    import ast
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "data" / "binary.py"
    mods = {n.names[0].name.split(".")[0] for n in ast.walk(ast.parse(src.read_text()))
            if isinstance(n, ast.Import)}
    mods |= {n.module.split(".")[0] for n in ast.walk(ast.parse(src.read_text()))
             if isinstance(n, ast.ImportFrom) and n.module}
    assert "pandas" not in mods
