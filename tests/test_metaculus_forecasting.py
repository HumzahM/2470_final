"""The Metaculus forecasting set and the pieces that select and score its RL.

- load_metaculus: unusable rows dropped, identical prompts collapsed, a
  contradictory group dropped whole, the prompt dated and with its background;
- drop_cross_split_series: a series in two splits leaves both, repeats inside
  one split stay;
- val_brier: the RL checkpoint selection scores with the table's rule
  (unparsed = p_before);
- binary_table: the two tasks' run names never collide.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from data.binary import MetaculusQuestion, load_metaculus, split_of  # noqa: E402


def row(**kw):
    base = dict(question="Will X happen by 2024?", background="Some context.",
                resolution_criteria="YES if X.", resolution=1, is_resolved=True,
                question_type="binary", date_begin="2024-08-01", date_resolve_at="2024-12-01",
                url="https://www.metaculus.com/questions/1/", nr_forecasters=50)
    base.update(kw)
    return base


def write_parquet(tmp_path, rows):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    path = tmp_path / "m.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return str(path)


def test_loader_drops_unusable_and_duplicates(tmp_path):
    path = write_parquet(tmp_path, [
        row(),
        row(),                                                   # identical copy
        row(question="Contest Q", resolution=0, url="a"),
        row(question="Contest Q", resolution=1, url="b"),        # same prompt, other outcome
        row(question="No criteria", resolution_criteria="  "),
        row(question="Open", is_resolved=False),
        row(question="Ambiguous", resolution=-1),
        row(question="Bad date", date_resolve_at="not a date"),
        row(question="Other", url="https://www.metaculus.com/questions/2/"),
    ])
    qs, counts = load_metaculus(path)
    assert sorted(q.title for q in qs) == ["Other", "Will X happen by 2024?"]
    assert counts == {"rows": 9, "unusable": 4, "duplicate_copies": 1, "contradictory": 2}


def test_prompt_carries_background_and_start_date():
    q = MetaculusQuestion(id="u", title="Will X?", background="BG text", rules="YES if X.",
                          open="2024-08-01", close="2024-12-01", outcome=1)
    p = q.prompt()
    assert "Question Start Date: 2024-08-01\n" in p
    assert "Question Background: BG text\n" in p
    assert "Resolution Criteria: YES if X." in p
    assert q.forecast_date == "2024-08-01" and q.day1 is None


@pytest.mark.parametrize("open_,close,want", [
    ("2023-01-01", "2023-09-30", "train"),
    ("2023-10-01", "2024-06-30", "val"),
    ("2023-11-01", "2024-09-01", "test"),
    ("2023-06-01", "2024-09-01", None),        # asked before the val start: purged
])
def test_metaculus_split(open_, close, want):
    q = MetaculusQuestion(id="u", title="t", background="", rules="r", open=open_, close=close, outcome=0)
    assert split_of(q, "2023-10-01", "2024-07-01") == want


def test_cross_split_series_are_dropped_whole():
    from make_binary_data import drop_cross_split_series

    def mq(title):
        return MetaculusQuestion(id=title, title=title, background="", rules="r",
                                 open="2024-01-01", close="2024-02-01", outcome=0)
    by = {"train": [mq("Will Russia capture Bakhmut by March 2023?"), mq("Will it rain in Paris in 2022?"),
                    mq("Will it rain in Paris in 2021?")],
          "val": [],
          "test": [mq("Will Russia capture Bakhmut by June 2024?"), mq("Will Tesla split its stock?")]}
    dropped = drop_cross_split_series(by)
    assert dropped == 2
    assert [q.title for q in by["train"]] == ["Will it rain in Paris in 2022?", "Will it rain in Paris in 2021?"]
    assert [q.title for q in by["test"]] == ["Will Tesla split its stock?"]


def test_val_brier_scores_unparsed_as_p_before(tmp_path):
    from val_brier import brier

    rows = [{"event_id": "a", "p_after": 1.0, "p_before": 0.3, "p_text": 0.8, "p_native": None},
            {"event_id": "b", "p_after": 0.0, "p_before": 0.3, "p_text": None, "p_native": 0.1}]
    path = tmp_path / "x.completions.json"
    path.write_text(json.dumps({"rows": rows}))
    assert brier(str(path), "baseline") == pytest.approx(((0.8 - 1) ** 2 + 0.3 ** 2) / 2)
    assert brier(str(path), "prob_marker") == pytest.approx(((0.3 - 1) ** 2 + 0.1 ** 2) / 2)


def test_table_run_names_differ_by_task():
    import binary_table as bt

    mc = bt.arms("Qwen3-8B", 32, "metaculus")
    mk = bt.arms("Qwen3-8B", 32, "binary")
    assert set(mc) == set(mk)
    for arm in mc:
        assert mc[arm][0] != mk[arm][0], arm
    assert mc["text RL s1"][0] == "Qwen3-8B-baseline-fold0-mc-s1-eveval_heldout-label-baseline"
    assert mc["pt RL s2"][0] == ("Qwen3-8B-prob_marker-fold0-mc-hL32-pwtc10-fm-rfc-s2-hrefit-fm"
                                 "-eveval_heldout-label-prob_marker")


def test_fit_candidates_drops_long_chains_and_empty_questions(monkeypatch):
    import types
    import make_binary_data as mbd

    class Tok:   # one token per character
        def __call__(self, text):
            return {"input_ids": list(text)}
    fake = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda _: Tok()))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(mbd, "render_prompt", lambda ev, arm: "p" * 10)
    monkeypatch.setattr(mbd, "completion", lambda head, arm, t: head)
    cands = {"a": [{"head": "x" * 100, "own": 0.3}, {"head": "x" * 900, "own": 0.4}],
             "b": [{"head": "x" * 900, "own": 0.5}]}
    by = {"a": {}, "b": {}}
    out, dropped = mbd.fit_candidates(cands, by, "tok", max_tokens=256 + 500)
    assert dropped == 2
    assert list(out) == ["a"] and [c["own"] for c in out["a"]] == [0.3]
