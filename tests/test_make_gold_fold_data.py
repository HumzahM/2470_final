"""The per-fold gold data: one chain, two arms, clipped targets, no leakage."""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLD = pathlib.Path("/data/lab/prob_token/news_match/gold_h6_obvious_v5.jsonl")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


mg = _load("make_gold_fold_data", "scripts/make_gold_fold_data.py")


@pytest.fixture(scope="module")
def gold():
    if not GOLD.exists():
        pytest.skip("gold corpus not present")
    return [json.loads(l) for l in GOLD.open()]


def chain(ev, answer, *, think=True, tail=""):
    head = ("<think>\nreasoning about it\n</think>\n" if think else "")
    return {"event_id": ev["event_id"], "cluster_id": ev["cluster_id"],
            "arm": "baseline",
            "prompt": mg.render_prompt(ev, "baseline"),
            "response": f"{head}<probability>{answer}</probability>{tail}",
            "head_target": answer}


def test_both_arms_get_the_identical_chain_and_differ_only_in_the_span(gold):
    ev = gold[0]
    ex, _, _ = mg.build([ev], {ev["event_id"]: chain(ev, 0.64)})
    b = mg.sft_rows(ex, [ev["event_id"]], "baseline")[0]
    m = mg.sft_rows(ex, [ev["event_id"]], "prob_marker")[0]
    hb, sb = mg.split_answer(b["response"])
    hm, sm = mg.split_answer(m["response"])
    assert hb == hm, "the arms were trained on different reasoning"
    assert sb == "0.640" and sm == "<|prob|>"
    assert b["head_target"] == m["head_target"] == 0.64


def test_the_target_is_clipped_in_both_arms(gold):
    lo, hi = gold[0], gold[1]
    ex, _, rep = mg.build([lo, hi], {lo["event_id"]: chain(lo, 0.004),
                                     hi["event_id"]: chain(hi, 0.998)})
    assert rep["clipped"] == 2
    for arm in mg.ARMS:
        r = {x["event_id"]: x for x in mg.sft_rows(ex, list(ex), arm)}
        assert r[lo["event_id"]]["head_target"] == 0.01
        assert r[hi["event_id"]]["head_target"] == 0.99
        assert r[hi["event_id"]]["target_bucket"] == 990
    b = {x["event_id"]: x for x in mg.sft_rows(ex, list(ex), "baseline")}
    assert b[hi["event_id"]]["response"].endswith("<probability>0.990</probability>"), \
        "the BASELINE must be taught the clipped number too, or the arms are uneven"


def test_an_unfinished_chain_is_dropped_not_patched(gold):
    a, b, c = gold[:3]
    ex, _, rep = mg.build([a, b, c], {
        a["event_id"]: chain(a, 0.5, tail=" and then more text"),
        b["event_id"]: dict(chain(b, 0.5), response="<think>\nnever closes "
                            "<probability>0.5</probability>"),
        c["event_id"]: chain(c, 0.5)})
    assert set(ex) == {c["event_id"]}
    assert rep["unfinished"] == 2


def test_a_chain_sampled_under_another_prompt_is_refused(gold):
    ev = gold[0]
    bad = dict(chain(ev, 0.5), prompt="a different question")
    ex, _, rep = mg.build([ev], {ev["event_id"]: bad})
    assert not ex and rep["prompt_mismatch"] == 1


def test_no_fold_trains_on_its_own_held_out_clusters(gold):
    chains = {e["event_id"]: chain(e, 0.5) for e in gold}
    ex, folds, _ = mg.build(gold, chains)
    by = {e["event_id"]: e["cluster_id"] for e in gold}
    seen = set()
    for f, sp in folds.items():
        held = {by[e] for e in sp["held"]}
        assert not held & {by[e] for e in sp["train"]}
        assert set(sp["sft_val"]) <= set(sp["train"])
        assert not set(sp["sft_val"]) & set(sp["sft_train"])
        seen |= set(sp["held"])
    assert seen == set(by), "every gold row is held out exactly once"


def test_rl_rows_carry_the_continuous_target_and_the_arms_own_prompt(gold):
    ev = gold[0]
    ex, _, _ = mg.build([ev], {ev["event_id"]: chain(ev, 0.5)})
    b = mg.rl_rows(ex, [ev["event_id"]], "baseline", 0)[0]
    m = mg.rl_rows(ex, [ev["event_id"]], "prob_marker", 0)[0]
    assert b["extra_info"]["p_after"] == pytest.approx(ev["p_after"])
    # 2026-12-16: the arms read the SAME prompt. The policy may not sample
    # <|prob|> (PT_BAN_MARKER); the forced path appends it at <probability>.
    assert b["prompt"][0]["content"] == m["prompt"][0]["content"]
    assert "<|prob|>" not in m["prompt"][0]["content"]


# ------------------------------------------------- all-K variants (2026-11-19)

def _raw_lines(gold, answers=(0.2, 0.5, 0.8)):
    out = []
    for g in gold:
        for v in answers:
            out.append(json.dumps({"event_id": g["event_id"],
                                   "text": f"reasoning {v}\n\n<probability>{v}</probability>"}))
        out.append(json.dumps({"event_id": g["event_id"], "text": "never finished"}))
    return out


def test_candidate_answer_reads_the_span_and_refuses_junk():
    assert mg.candidate_answer("x <probability>0.62</probability>") == 0.62
    assert mg.candidate_answer("x <probability>high</probability>") is None
    assert mg.candidate_answer("x <probability>0.6</probability> trailing") is None


def test_random_select_ignores_the_outcome(gold):
    by = {g["event_id"]: g for g in gold}
    cands = mg.candidates_from_raw(_raw_lines(gold), by)
    e = gold[0]["event_id"]
    assert len(cands[e]) == 3, "the unfinished candidate must be dropped"
    a = mg.pick(cands[e], e, select="random", p_after=0.01)
    b = mg.pick(cands[e], e, select="random", p_after=0.99)
    assert a is b, "random selection moved with p_after"
    assert mg.pick(cands[e], e, select="best", p_after=0.79)["own"] == 0.8


def test_head_rows_cover_every_candidate_with_the_chosen_target(gold):
    by = {g["event_id"]: g for g in gold}
    cands = mg.candidates_from_raw(_raw_lines(gold), by)
    ids = [g["event_id"] for g in gold[:3]]
    own = mg.head_rows(by, cands, ids, "own")
    truth = mg.head_rows(by, cands, ids, "truth")
    assert len(own) == len(truth) == 9
    assert sorted({r["head_target"] for r in own}) == [0.2, 0.5, 0.8]
    for r in truth:
        assert r["head_target"] == mg.clip_target(float(by[r["event_id"]]["p_after"]))
        assert r["response"].endswith("<probability><|prob|></probability>")
        assert r["own"] in (0.2, 0.5, 0.8)
