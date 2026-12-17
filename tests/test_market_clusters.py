"""Near-duplicate markets must collapse, or n is inflated and splits leak.

Polymarket lists serial variants of one question -- nine ids for "Will the US
strike Iran next?", date ladders, threshold ladders. One article matched to
fourteen of them yields fourteen near-copy events, which narrows every
confidence interval and puts the same question on both sides of a
train/test split. Six independent judging agents each reported this
unprompted, which is how it was found.
"""

from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import market_clusters as mc  # noqa: E402


def m(mid, q):
    return {"id": mid, "question": q}


# --- the signature ------------------------------------------------------

def test_date_variants_share_a_signature():
    assert mc.signature("Will the US strike Iran by June 15?") == \
        mc.signature("Will the US strike Iran next?")


def test_threshold_variants_share_a_signature():
    assert mc.signature("Will Bitcoin reach $200,000 by March 31?") == \
        mc.signature("Will Bitcoin reach $130,000 by March 31?")


def test_word_order_does_not_split_a_cluster():
    assert mc.signature("Will Trump meet Xi before July?") == \
        mc.signature("Will Xi meet Trump before July?")


def test_genuinely_different_questions_do_not_collapse():
    pairs = [
        ("Will the Fed cut rates by June?", "Will the Fed hike rates by June?"),
        ("Will Arsenal win the Premier League?",
         "Will Liverpool win the Premier League?"),
        ("US forces enter Iran by April 30?",
         "US forces enter Venezuela by April 30?"),
    ]
    for a, b in pairs:
        assert mc.signature(a) != mc.signature(b), (a, b)


def test_a_day_name_is_stripped_like_a_date():
    assert mc.signature("Government shutdown Saturday?") == \
        mc.signature("Government shutdown Monday?")


def test_an_empty_or_missing_question_does_not_crash():
    assert mc.signature(None) == ""
    assert mc.signature("") == ""
    assert mc.signature("the a of to") == ""


def test_the_signature_is_order_insensitive_but_not_content_insensitive():
    s = mc.signature("Will Zelenskyy wear a suit before July?")
    assert "zelenskyy" in s and "suit" in s
    assert "july" not in s, "a month must be stripped"
    assert "will" not in s, "filler must be stripped"


# --- clustering ---------------------------------------------------------

def test_serial_variants_land_in_one_cluster():
    ms = [m(1, "Will the US strike Iran by June 15?"),
          m(2, "Will the US strike Iran by June 22?"),
          m(3, "Will the US strike Iran next?"),
          m(4, "Will the Fed cut rates by June?")]
    cl = mc.cluster(ms)
    assert cl["1"] == cl["2"] == cl["3"]
    assert cl["4"] != cl["1"]


def test_every_market_gets_a_cluster():
    ms = [m(i, f"Will event {i} with subject alpha{i} happen?")
          for i in range(20)]
    cl = mc.cluster(ms)
    assert set(cl) == {str(i) for i in range(20)}


def test_clustering_is_stable_across_input_order():
    ms = [m(1, "Will the US strike Iran by June 15?"),
          m(2, "Will the Fed cut rates by June?"),
          m(3, "Will the US strike Iran next?")]
    a = mc.cluster(ms)
    b = mc.cluster(list(reversed(ms)))
    assert (a["1"] == a["3"]) and (b["1"] == b["3"])
    assert (a["1"] == a["2"]) == (b["1"] == b["2"])


def test_markets_with_no_distinguishing_content_do_not_merge_everything():
    """An empty signature must not become one giant cluster silently."""
    ms = [m(1, "the a of"), m(2, "to in on"),
          m(3, "Will the Fed cut rates by June?")]
    cl = mc.cluster(ms)
    assert cl["1"] == cl["2"] == "c_empty"
    assert cl["3"] != "c_empty"


def test_cluster_sizes_reports_a_distribution():
    ms = [m(1, "Will the US strike Iran by June 15?"),
          m(2, "Will the US strike Iran next?"),
          m(3, "Will the Fed cut rates by June?")]
    assert mc.cluster_sizes(ms) == {2: 1, 1: 1}


# --- what this is for ---------------------------------------------------

def test_the_module_says_why_over_merging_is_the_safer_error():
    doc = mc.__doc__ or ""
    assert "inflat" in doc.lower()
    assert "split" in doc.lower()


# --- the id has to survive a process boundary ---------------------------

def test_the_cluster_id_is_the_same_in_a_fresh_interpreter():
    """IT WAS NOT. cluster_id was f"c{abs(hash(sig)) % 10**10:010d}" and
    CPython salts str.__hash__ per process (PYTHONHASHSEED), so every build
    labelled the same question differently. The grouping was always right --
    it is keyed on the signature, not the id -- so nothing inside a single
    run looked wrong, and the cluster COUNTS and the cluster bootstrap were
    correct all along.

    What broke was every join BETWEEN files. eval_market_update.py
    --held-out-against reads the cluster_id set out of the RL training
    events and refuses any event that shares one; across two builds the two
    id spaces are disjoint, so it passed unconditionally. Real numbers:
    events_burst_h72.jsonl shares 790 clusters and 1,908 of its 3,523
    events with split_scaled_h72_train.jsonl by question text, and zero
    cluster_id strings.

    Two subprocesses with DIFFERENT seeds, because that is the condition
    the bug needed; same-process equality would pass on the old code.
    """
    import subprocess

    prog = (
        "import sys; sys.path.insert(0, 'scripts');"
        "import market_clusters as mc;"
        "print(mc.cluster_id(mc.signature('Will the US strike Iran by June 15?')))"
    )
    out = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        r = subprocess.run([sys.executable, "-c", prog], capture_output=True,
                           text=True, env=env,
                           cwd=str(pathlib.Path(__file__).resolve().parents[1]))
        assert r.returncode == 0, r.stderr
        out.append(r.stdout.strip())
    assert out[0] == out[1], (
        f"PYTHONHASHSEED=1 gave {out[0]}, =2 gave {out[1]}: the id is "
        "salted, so no cluster_id written to disk can be joined against "
        "one written by another process"
    )
    assert out[0].startswith("c") and len(out[0]) == 11, out[0]


def test_the_id_is_a_function_of_the_signature_only():
    """Two spellings of one question must land on one id, and that is what
    makes the id a safe join key -- it carries no build state."""
    a = mc.cluster([m(1, "Will the US strike Iran by June 15?")])["1"]
    b = mc.cluster([m(2, "Will the US strike Iran next?")])["2"]
    assert a == b == mc.cluster_id(mc.signature("will US strike Iran"))
