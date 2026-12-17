"""No SLURM script may test a ${LAB} path before it has staged one.

/hpc_temp is NODE-LOCAL. Nothing under ${LAB} exists on a fresh node until
pt_stage has copied it from bll01, so a `[ -d "${LAB}/..." ]` guard placed above
the staging block always fails -- instantly, on an allocated GPU, with a message
that looks like missing data rather than misordered code.

This has happened three times:

  254644        the warm-start data directory, discovered before staging
  254647-254649 the init checkpoint, checked before staging
  297819        the tied input arm's head file, one second into an allocation

Each time the fix was to move one line, and each time the next edit reintroduced
it somewhere else. A comment in the script was not enough; this is the check
that holds the invariant.
"""

from __future__ import annotations

import pathlib
import re

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
SLURM = sorted((REPO / "pythia").glob("slurm_*.sh"))

#: A test of a path under ${LAB}, e.g. [ -d "${LAB}/models/x" ] or [ -f "${INIT}" ]
#:
#: The optional `!` and PROB_INPUT_HEAD were both added after job 297819,
#: which checked `[ ! -f "${PROB_INPUT_HEAD}" ]` before staging and died in a
#: second on an allocated GPU. Neither form was matched: the negation sat
#: between the bracket and the flag, and the variable was not in the list. The
#: docstring above says a comment in the script was not enough; a guard that
#: does not match the new spelling is not enough either, so the pattern is
#: widened rather than the case added as its own test.
LAB_TEST = re.compile(
    r'\[\s*!?\s*-[dfe]\s+"\$\{'
    r'(LAB|INIT|MODEL|TRAIN_PARQUET|WARM_DIR|PROB_INPUT_HEAD|PROB_HEAD_FILE)')
#: pt_stage as a COMMAND, wherever a command can begin. Anchoring it to the
#: start of a line missed
#:
#:     "${LAB}/"*) pt_stage "${INIT#"${LAB}/"}" ;;
#:
#: in slurm_continued_rl.sh, where the stage sits inside a case arm -- so the
#: "first stage" was found 21 lines too late and a head check that is
#: correctly placed after it was reported as being before it. A detector that
#: cries wolf gets widened and then ignored, which is worse than not having
#: it: the whole point of this file is that the invariant survives the next
#: edit.
STAGE = re.compile(r'(?:^|[;&|)]|&&|\|\|)\s*(pt_stage|pt_stage_file)\b')


@pytest.mark.parametrize("path", SLURM, ids=lambda p: p.name)
def test_lab_paths_are_not_checked_before_staging(path):
    lines = path.read_text().splitlines()
    first_stage = next((i for i, line in enumerate(lines) if STAGE.search(line)), None)
    if first_stage is None:
        pytest.skip(f"{path.name} stages nothing")

    # A CHECK THAT GUARDS A STAGE IS NOT A CHECK THAT PRE-EMPTS ONE.
    #
    # The invariant here is about a test that can FAIL THE JOB before the
    # data has arrived -- `[ -f "${LAB}/x" ] || exit 1` on a fresh node,
    # where /hpc_temp is empty because it is node-local. That is the bug
    # this file exists for.
    #
    # It is not the same shape as a test whose purpose is to DECIDE whether
    # to stage:
    #
    #     if [ -d "${LAB}/${MODEL_REL}" ] && [ -f ".../config.json" ]; then
    #         echo "  model already on $(hostname -s) (not staging)"
    #     else
    #         pt_stage "${MODEL_REL}" || exit 1
    #     fi
    #
    # On a fresh node that is false and it stages, which is correct. It was
    # added because the durable tier is not always usable -- bll01 at load
    # average 85, a 200 MB write unfinished after 60 seconds -- so a model
    # merged on a node has to be readable by an eval pinned to that node,
    # and staging over a locally BUILT directory would pull durable's
    # partial copy on top of a good model.
    #
    # So an early ${LAB} test is allowed only when a pt_stage follows it
    # closely enough to be its else branch. A bare abort still fails.
    early = []
    for i, line in enumerate(lines[:first_stage]):
        if not LAB_TEST.search(line):
            continue
        # DOES IT ABORT? That is the whole distinction, and my first attempt
        # got it wrong in the direction that matters: "a pt_stage appears
        # within eight lines" let a bare
        #
        #     [ -f "${LAB}/x" ] || { echo FATAL; exit 1; }
        #
        # through, because the legitimate stage further down was inside the
        # window. Verified by reintroducing exactly that and watching the
        # suite stay green.
        #
        # So the rule is about the line's own failure behaviour. A test that
        # exits on a missing ${LAB} path before anything is staged is the
        # bug. A test that OPENS A BRANCH whose other arm stages is not.
        stripped = line.strip()
        aborts = ("exit" in stripped or "FATAL" in stripped
                  or "return 1" in stripped)
        opens_branch = stripped.startswith(("if ", "elif "))
        # PER LINE, not on a joined window: STAGE anchors on `^` without
        # re.M, so searching "\n".join(...) only matches the window's first
        # line, which is the `if` itself.
        guards_a_stage = (opens_branch and not aborts
                          and any(STAGE.search(l) for l in lines[i:i + 8]))
        if guards_a_stage:
            continue          # the guard ON a stage, not a pre-emption of one
        early.append((i + 1, line.strip()))
    assert not early, (
        f"{path.name} tests a staged path before the first pt_stage "
        f"(line {first_stage + 1}), with no pt_stage following it:\n"
        + "\n".join(f"  line {n}: {text}" for n, text in early)
        + "\n/hpc_temp is node-local, so this check always fails on a fresh"
          " node. If the intent is to SKIP staging when the data is already"
          " local, put the pt_stage in the else branch."
    )


@pytest.mark.parametrize("path", SLURM, ids=lambda p: p.name)
def test_scripts_that_read_lab_data_also_stage_it(path):
    """A job that reads ${LAB} and stages nothing only works by luck -- on a
    node where a previous job happened to leave the data. slurm_eval.sh did
    exactly that until it was caught."""
    text = path.read_text()
    # A script that only WRITES under ${LAB} (the bootstrap builds a smoke
    # checkpoint there) has nothing to stage. Only reads matter.
    reads_lab = bool(re.search(
        r'(--model[_-]dir|--base-model|--examples|model\.partial_pretrain|'
        r'INIT=|MODEL=|TRAIN_PARQUET=|data\.train_files)[^\n]*\$\{LAB\}/', text))
    stages = bool(STAGE.search(text, 0) or re.search(r'^\s*pt_stage', text, re.M))
    if reads_lab and "--gres" in text:
        assert stages, (
            f"{path.name} reads ${{LAB}} model/data paths but never calls "
            "pt_stage. /hpc_temp is node-local and --dependency=afterok does "
            "NOT pin the node, so this can only work by accident."
        )


# ---------------------------------------------------------------------------
# Staleness. pt_stage fingerprints the SOURCE of a directory, because a node
# holding an old copy would otherwise train from it silently. pt_stage_file
# did not, and it stages the one file whose CONTENT decides what gets built:
# requirements-verl.lock names the venv (venv-<sha256 prefix>). A node holding
# yesterday's lock keeps building yesterday's venv, so adding a dependency to
# the lock changes nothing and the failure looks like the dependency still
# being absent.
# ---------------------------------------------------------------------------


def test_pt_stage_file_fingerprints_its_source():
    text = (REPO / "pythia/lib/paths.sh").read_text()
    body = text[text.index("pt_stage_file()"):text.index("pt_ensure_label_venv()")]
    assert "stat -c '%s:%Y'" in body, (
        "pt_stage_file reuses any existing file without checking the source"
    )
    assert "restaging" in body
    # The unconditional early return is what made it stale.
    assert 'if [ -f "${dst}" ]; then\n        touch "${dst}"\n        return 0' not in body


# ---------------------------------------------------------------------------
# Archiving the RL run. slurm_continued_rl.sh had no pt_push at all -- the
# longest, most expensive job in the project, writing checkpoints and logs to
# node-local /hpc_temp, which is purged after 14 days. A six-day run would
# have left its entire result there, including the per-step marker-rate trace
# that is this experiment's headline metric.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Concurrency. pt_stage has always been locked; pt_stage_file was not, which
# was harmless while the only staged file was a 4 KB lock. The candidate pool
# is 1.4 GB and slurm_relevance_scale.sh is an ARRAY -- up to 8 tasks land on
# one node and every one of them would pull its own copy of the same file
# over the same link before any of them started work.
# ---------------------------------------------------------------------------


def test_pt_stage_file_serialises_concurrent_tasks():
    text = (REPO / "pythia/lib/paths.sh").read_text()
    body = text[text.index("pt_stage_file()"):text.index("pt_ensure_label_venv()")]
    assert "flock 9" in body, (
        "pt_stage_file is lock-free; an array job pulls the 1.4 GB candidate "
        "pool once per task"
    )
    # The fingerprint check has to be INSIDE the lock, or two tasks both see
    # no file and both transfer anyway.
    lock = body.index("flock 9")
    assert body.index('if [ -f "${dst}" ]', lock) > lock
    # And the marker is written only after rsync succeeds, or a later task
    # skips a partial copy -- the same rule pt_stage already follows.
    marker = body.index('printf \'%s\' "${fingerprint}" > "${marker}"')
    assert body.index("FATAL: could not stage") < marker


def test_the_lock_failure_propagates():
    """A subshell's exit status is lost unless the caller checks it. Without
    `|| return 1` a failed stage returns 0 and the job proceeds to read a
    file that is not there."""
    text = (REPO / "pythia/lib/paths.sh").read_text()
    body = text[text.index("pt_stage_file()"):text.index("pt_ensure_label_venv()")]
    assert ') 9>"${lock}" || return 1' in body


# ---------------------------------------------------------------------------
# The scale-up array.
# ---------------------------------------------------------------------------


class TestTheSamplerStagesTheEventsItWasGiven:
    """It used to stage the DEFAULT split name whatever EVENTS said.

    So a run pointed at a filtered event file staged the unfiltered split
    under its own name and then died opening the file it had been told to
    read -- and the near miss is worse than the failure: had the names
    happened to coincide, it would have sampled the whole corpus while its
    log said "moved005".
    """

    @staticmethod
    def _sh(name):
        return (pathlib.Path(__file__).resolve().parents[1]
                / "pythia" / name).read_text()

    def test_the_staged_path_comes_from_events(self):
        src = self._sh("slurm_sample_belief_reasoning.sh")
        assert 'pt_stage_file "${EVENTS#${LAB}/}"' in src
        assert 'pt_stage_file "${SPLIT}_${HALF}.jsonl"' not in src

    def test_a_missing_events_file_is_fatal_not_silent(self):
        src = self._sh("slurm_sample_belief_reasoning.sh")
        assert 'FATAL: no events file ${EVENTS}' in src

    def test_both_launchers_stage_the_same_way(self):
        """The eval has had this shape for a while; they must not drift."""
        for name in ("slurm_sample_belief_reasoning.sh",
                     "slurm_eval_market.sh"):
            src = self._sh(name)
            assert '"${LAB}"/*)' in src, name
            assert "pt_stage_file" in src, name


class TestTheChainNameCarriesTheEventCut:
    """Arm, prior, half, k, n -- and, now, which events.

    Two jobs were submitted over the moved-market cut before this existed.
    They would have written filtered chains to
    baseline-text-train-k2-n4000.jsonl, the unfiltered file's own name, and
    the only record of the difference would have been a slurm log that gets
    purged. They were cancelled; this is why.

    The fragment is executed rather than read, because the tag is built by
    string surgery on two basenames and the interesting cases are the ones
    where the names do not line up.
    """

    @staticmethod
    def _fragment():
        src = (pathlib.Path(__file__).resolve().parents[1]
               / "pythia" / "slurm_sample_belief_reasoning.sh").read_text()
        start = src.index('EV_SUFFIX=""')
        end = src.index("\n", src.index('OUT_REL="data/belief_sft_chains/'))
        return src[start:end] + '\necho "OUT_REL=${OUT_REL}"\n'

    def _run(self, tmp_path, **env):
        import os
        import subprocess
        f = tmp_path / "name.sh"
        f.write_text(self._fragment())
        base = {k: v for k, v in os.environ.items()
                if k in {"PATH", "HOME", "LANG"}}
        env = {"ARM": "baseline", "PRIOR": "text", "HALF": "train",
               "K": "2", "LIMIT": "4000", "PROMPT_VARIANT": "none",
               "SPLIT": "news_match/split_scaled_h72", **env}
        r = subprocess.run(["bash", "-u", str(f)], env={**base, **env},
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip().split("OUT_REL=")[1]

    def test_the_plain_half_keeps_its_existing_name(self, tmp_path):
        """Chains already on disk must not be orphaned by this change."""
        out = self._run(tmp_path, EVENTS="/lab/news_match/"
                                         "split_scaled_h72_train.jsonl")
        assert out == "data/belief_sft_chains/baseline-text-train-k2-n4000.jsonl"

    def test_a_cut_of_that_half_is_tagged_by_what_differs(self, tmp_path):
        out = self._run(tmp_path, EVENTS="/lab/news_match/"
                                         "split_scaled_h72_train_moved005.jsonl")
        assert out.endswith("baseline-text-train-k2-n4000-moved005.jsonl"), out

    def test_an_unrelated_file_keeps_its_whole_name(self, tmp_path):
        """A wrong-but-plausible tag is worse than a long one."""
        out = self._run(tmp_path, EVENTS="/lab/news_match/handpicked_42.jsonl")
        assert out.endswith("-handpicked_42.jsonl"), out

    def test_two_base_models_cannot_collide(self, tmp_path):
        """The gold port samples three base models on one event file. Without
        the model in the name they share a path and each overwrites the last."""
        ev = "/lab/news_match/gold_h6_obvious_v5.jsonl"
        a = self._run(tmp_path, EVENTS=ev, MODEL_REL="models/Qwen3-8B")
        b = self._run(tmp_path, EVENTS=ev, MODEL_REL="models/gemma-4-26B-A4B-it")
        assert a != b, (a, b)
        assert a.endswith("-mQwen3-8B.jsonl"), a

    def test_a_merged_model_keeps_the_existing_name(self, tmp_path):
        """Every chain file on disk came from merged/<arm>; scoping the model
        tag to models/* is what keeps them from being orphaned."""
        out = self._run(tmp_path, EVENTS="/lab/news_match/"
                                         "split_scaled_h72_train.jsonl",
                        MODEL_REL="merged/qwen3-8b-baseline-step84")
        assert out == "data/belief_sft_chains/baseline-text-train-k2-n4000.jsonl"

    def test_two_cuts_cannot_collide(self, tmp_path):
        a = self._run(tmp_path, EVENTS="/lab/x/split_scaled_h72_train_moved005.jsonl")
        b = self._run(tmp_path, EVENTS="/lab/x/split_scaled_h72_train_moved010.jsonl")
        assert a != b, (a, b)


    def test_the_prompt_variant_is_in_the_name(self, tmp_path):
        """Chains sampled under two prompts are two datasets.

        The clause cuts the model's mean update fourfold, so its targets are
        a different policy -- which is the reason to sample under it, and the
        reason the file cannot share a name with the plain one.
        """
        plain = self._run(tmp_path, EVENTS="/lab/x/split_scaled_h72_train.jsonl")
        anch = self._run(tmp_path, EVENTS="/lab/x/split_scaled_h72_train.jsonl",
                         PROMPT_VARIANT="anchor")
        assert plain.endswith("baseline-text-train-k2-n4000.jsonl"), plain
        assert anch.endswith("baseline-text-train-k2-n4000-panchor.jsonl"), anch

    def test_the_cut_and_the_prompt_both_land(self, tmp_path):
        out = self._run(tmp_path, PROMPT_VARIANT="anchor",
                        EVENTS="/lab/x/split_scaled_h6_train_moved1h002.jsonl")
        assert out.endswith("-split_scaled_h6_train_moved1h002-panchor.jsonl"), out
