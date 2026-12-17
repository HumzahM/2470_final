"""The headline number must not be measured on training data.

slurm_eval_market.sh defaulted EVENTS to
`data/market_moves/events_selected.jsonl`, the 1,711-event file this project
started from. RL now trains on the 44,352-event EARLIER half of the
92,428-event scaled set. Nothing related the two files -- they were built from
the same Polymarket source months apart -- so the default would have scored
every arm partly on its own training data and produced a Brier that looks
exactly like the one wanted.

The unit of leakage is the CLUSTER, not the event and not the date. Polymarket
lists serial variants of the same question ("will X happen by March",
"...by April"), so a date cut alone leaks: scripts/split_events.py purges
clusters that span the cut, and this is the same check applied again at
scoring time, where the number is actually read.
"""

import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
EVAL = REPO / "scripts" / "eval_market_update.py"
JOB = REPO / "pythia" / "slurm_eval_market.sh"


def _as_words(cluster):
    """Cluster ids are digits, and market_clusters.signature() STRIPS digits
    (a threshold ladder must collapse) AND drops tokens of two characters or
    fewer, so "c1" and "c8" both reduce to the empty signature and every
    synthetic cluster would look like one. Spell each digit as a
    three-letter syllable so distinct ids stay distinct questions."""
    syl = ("zim", "vor", "lax", "quen", "brim", "thal", "nyx", "gorp",
           "wend", "plik")
    return " ".join(syl[int(d)] for d in cluster if d.isdigit()) or "zim"


def _event(cluster, i, question=None):
    """THE QUESTION IS DERIVED FROM THE CLUSTER, because that is the real
    direction of the dependency: market_clusters.cluster() reads the question
    and emits the id, never the reverse. These tests used to give every event
    a distinct ``q{i}`` while sharing a cluster_id by hand, which no build can
    produce -- and it hid the bug, since the guard then had only the id to go
    on and the id is what was broken."""
    return {"cluster_id": cluster,
            "question": question or f"Will {_as_words(cluster)} happen?",
            "p_before": 0.4, "p_after": 0.5,
            "window_start": f"2026-03-{(i % 28) + 1:02d}T00:00:00Z",
            "window_end": f"2026-03-{(i % 28) + 1:02d}T12:00:00Z",
            "news": []}


def _write(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def _run(tmp_path, eval_events, train_events):
    """--dry-run, so nothing is loaded onto a GPU: the guard runs before the
    model does, which is the only placement that saves an allocation."""
    ev = _write(tmp_path / "eval.jsonl", eval_events)
    tr = _write(tmp_path / "train.jsonl", train_events)
    return subprocess.run(
        [sys.executable, str(EVAL), "--model", "unused", "--arm", "baseline",
         "--events", str(ev), "--held-out-against", str(tr), "--dry-run"],
        capture_output=True, text=True, cwd=str(REPO), timeout=180)


def test_a_shared_cluster_is_refused(tmp_path):
    """One overlapping cluster is enough: the serial variants of a question
    share almost all of their news and most of their price path."""
    train = [_event("c1", i) for i in range(4)]
    ev = [_event("c9", 10), _event("c1", 11)]          # c1 was trained on
    r = _run(tmp_path, ev, train)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "not a held-out measurement" in r.stdout, r.stdout
    assert "c1" in r.stdout, "the offending cluster has to be named"


def test_a_clean_split_passes_and_says_so(tmp_path):
    """Silence would be indistinguishable from the guard not running."""
    train = [_event("c1", i) for i in range(4)]
    ev = [_event("c9", 10), _event("c8", 11)]
    r = _run(tmp_path, ev, train)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "held out: 0 of 2 events" in r.stdout, r.stdout


def test_the_job_defaults_to_the_later_half_and_proves_it():
    """Both halves, because the proof needs the training one too.

    Read off the ASSIGNMENT, not off the file. Asserting that the string
    "events_selected.jsonl" is absent anywhere in the script failed on the
    comment explaining why it was removed -- the fourth time a negative
    assertion in this suite has forbidden documenting the mistake it guards.
    What matters is what EVENTS defaults TO.
    """
    import re
    text = JOB.read_text()

    def default(name):
        # The default is allowed to CONTAIN ${...}: EVENTS resolves to
        # "${LAB}/${SPLIT}_test.jsonl", and bash expands that correctly
        # (verified) because it tracks brace nesting. A `[^}]*` body does
        # not, and matched nothing at all. This is adjacent to -- but not the
        # same as -- the real bash trap already recorded in
        # build_scaled_events.sh, where the default held a LITERAL "{h}" and
        # bash really did end the expansion at the first brace.
        # `:?-` ACCEPTS BOTH FORMS, deliberately. HELD_OUT_AGAINST uses the
        # bare `-` so that an explicitly EMPTY value is honoured, which is the
        # escape hatch its own FATAL message instructs the caller to use;
        # `:-` would substitute the default over an empty value and make that
        # instruction impossible to follow (job 312328). Which form each
        # variable uses is pinned separately below -- this helper only cares
        # that the default is overridable at all.
        m = re.search(rf'^{name}="\$\{{{name}:?-(.*)\}}"$', text, re.M)
        assert m, f"{name} is not an overridable default in {JOB.name}"
        return m.group(1)

    events = default("EVENTS")
    assert events.endswith("_test.jsonl"), (
        f"EVENTS defaults to {events!r}; the headline number is measured on "
        "the held-out LATER half"
    )
    assert "events_selected" not in events, (
        f"EVENTS defaults to {events!r}, the 1,711-event file this project "
        "started from, which overlaps the RL training half"
    )
    held = default("HELD_OUT_AGAINST")
    assert held.endswith("_train.jsonl"), (
        f"HELD_OUT_AGAINST defaults to {held!r}; the guard needs the "
        "training half to check against"
    )
    assert "--held-out-against" in text, \
        "the job must pass the training half so the guard can run"


def test_the_leak_guard_can_actually_be_switched_off():
    """`HELD_OUT_AGAINST=` must reach the eval as EMPTY.

    The launcher's own FATAL tells the caller to "Set HELD_OUT_AGAINST= to
    skip". Under `${VAR:-default}` that is a lie: bash substitutes the
    default for an empty value as well as an unset one, so the documented
    escape hatch could not be taken and job 312328 died refusing 421 of 775
    events over a leak that did not apply -- the model under test was warm
    started from the binary/belief SFT and had never seen a market event, so
    it was held out on all of them by construction.

    Pinned as its own test because the shared `default()` helper above
    accepts either form; only this one says which form HELD_OUT_AGAINST must
    use, and why reverting it breaks a documented interface.
    """
    import re
    import subprocess
    text = JOB.read_text()

    assert re.search(r'^HELD_OUT_AGAINST="\$\{HELD_OUT_AGAINST-', text, re.M), (
        "HELD_OUT_AGAINST must use `${VAR-default}`, not `${VAR:-default}`: "
        "the colon form overrides an explicitly empty value and makes the "
        "skip the FATAL message documents impossible")

    # And the behaviour itself, not just the spelling.
    probe = ('LAB=/lab; SPLIT=sp; '
             'H="${HELD_OUT_AGAINST-${LAB}/${SPLIT}_train.jsonl}"; '
             'printf "[%s]" "$H"')
    empty = subprocess.run(["bash", "-c", probe], capture_output=True,
                           text=True, env={"HELD_OUT_AGAINST": "",
                                           "PATH": "/usr/bin:/bin"})
    unset = subprocess.run(["bash", "-c", probe], capture_output=True,
                           text=True, env={"PATH": "/usr/bin:/bin"})
    assert empty.stdout == "[]", (
        f"an empty HELD_OUT_AGAINST resolved to {empty.stdout}, so the guard "
        "cannot be switched off")
    assert unset.stdout == "[/lab/sp_train.jsonl]", (
        f"an unset HELD_OUT_AGAINST resolved to {unset.stdout}; the default "
        "must still protect a caller who says nothing")


def test_the_cap_does_not_silently_choose_four_days():
    """--n is a wall-clock decision. Taking a chronological prefix makes it a
    decision about WHICH days the headline describes as well: the first 2,000
    of 23,107 events span four days and carried a do-nothing Brier 47% above
    the full window's."""
    src = EVAL.read_text()
    assert "events[::len(events) // a.n]" in src, \
        "--n must sample across the window, not off the front"
    assert "events = events[:a.n]" not in src, "the prefix is back"


def test_the_eval_does_not_pin_a_gpu_model():
    """A typed GRES silently excludes whole nodes.

    It was `--gres=gpu:h200:1`. pgpu009 has h100s, and that is where
    bernoulli/text's merged model happened to be built, so pinning an eval
    there failed with "Requested node configuration is not available".

    That matters more than it sounds because of WHY evals get pinned: when
    the durable tier is unusable -- bll01 at load average 85, a 200 MB write
    not finishing in 60 seconds -- the only way to read a merged model is a
    job on the node that built it. A typed card request turns "this node" and
    "a node with this GPU" into one constraint and loses.

    The project has already paid for this once: the SFT jobs would not
    schedule until their H200 request became an untyped gpu:2.
    """
    import re

    text = JOB.read_text()
    gres = [l for l in text.splitlines()
            if l.startswith("#SBATCH") and "--gres" in l]
    assert gres, "the eval asks for no GPU at all"
    for line in gres:
        m = re.search(r'--gres=gpu:([^\s]+)', line)
        assert m, line
        spec = m.group(1)
        assert re.fullmatch(r"\d+", spec), (
            f"--gres=gpu:{spec} names a card model, which excludes nodes "
            "that could run this. Ask for a count."
        )

def test_a_leak_is_caught_when_the_two_files_disagree_about_ids(tmp_path):
    """THE REGRESSION. cluster_id was f"c{abs(hash(sig))...}" and
    str.__hash__ is salted per interpreter, so an events file and the
    training file it is checked against carried different ids for the same
    question. The guard compared id sets, found them disjoint, and passed.

    Measured on the real files: events_burst_h72.jsonl and
    split_scaled_h72_train.jsonl share 790 clusters and 1,908 events by
    question text, and share exactly zero cluster_id strings. The guard
    printed "held out: 0 of 3,523 events".

    So the leak here is spelled the way a real pair of builds spells it:
    same question, different id.
    """
    q = "Will the US strike Iran by June 15?"
    train = [_event("c1111111111", i, question=q) for i in range(4)]
    ev = [_event("c9", 10), _event("c2222222222", 11, question=q)]
    r = _run(tmp_path, ev, train)
    assert r.returncode == 1, (
        "the same question under a different cluster_id is the same leak:\n"
        + r.stdout + r.stderr
    )
    assert "not a held-out measurement" in r.stdout, r.stdout


def test_the_guard_does_not_key_on_the_cluster_id_string():
    """Belt and braces on the above: a future edit that goes back to
    comparing ids would pass that test only until someone re-salted."""
    src = EVAL.read_text()
    body = src.split('"""', 2)[2]
    assert 'signature(e.get("question"))' in body, \
        "the guard must join on the question, which is stable across builds"
    assert 'e.get("cluster_id") in trained' not in body, \
        "joining on cluster_id compares two different id spaces"
