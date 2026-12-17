"""Shared test fixtures.

The upstream patch's preamble registers an ``atexit`` hook that writes channel-
usage counts to ``$PROB_USAGE_OUT``. Tests that exec that preamble inherit the
hook, so without this it fires at interpreter shutdown and drops a
``prob_token_usage.json`` into the repo on every run, printing a line of noise
with it. Point it at a temp file for the whole session instead.
"""

from __future__ import annotations

import os
import re
import tempfile

import pytest


# ── the one place that knows what the ship command looks like ──────────────
#: `pythia_sync`'s rsync, matched at line start on COMMENT-STRIPPED code.
#: A pattern, not a literal: three tests carried the literal
#: "rsync -az --delete" and all three broke on 2026-11-12 when the flags
#: gained -k (data/ became a symlink to a path the cluster cannot see, so the
#: sync must dereference it -- see notes/data_layout.md). The flags are the
#: part that changes; `rsync <flags> --delete` is the invariant. Two earlier
#: incidents came from matching the literal inside a COMMENT that quotes the
#: dangerous command, which is why callers strip comments first.
SHIP_RE = re.compile(r"^\s*rsync\s+-[A-Za-z]+\s+--delete\b", re.M)


def ship_invocation(code):
    """The rsync that ships the tree, as a `re.Match`.

    `code` must already have comment lines removed. Raises rather than
    returning None, so a caller cannot slice against a silent 0.
    """
    match = SHIP_RE.search(code)
    if match is None:
        raise AssertionError(
            "no `rsync -<flags> --delete` invocation found in the code. If "
            "the ship command was rewritten, update SHIP_RE in "
            "tests/conftest.py -- it is the single place the tests know its "
            "shape, and duplicating it here is what broke them before.")
    return match


@pytest.fixture(scope="session", autouse=True)
def _redirect_prob_usage_output():
    directory = tempfile.mkdtemp(prefix="prob-token-tests-")
    previous = os.environ.get("PROB_USAGE_OUT")
    os.environ["PROB_USAGE_OUT"] = os.path.join(directory, "prob_token_usage.json")
    yield
    # Left in place deliberately: the atexit hook runs after this fixture tears
    # down, so the variable must still point somewhere writable.
    if previous is not None:
        pass


# ── the suite must not depend on the submitting shell's exports ─────────────
#
# Found by job 257801, a 2-GPU smoke run that died in its own preflight gate
# after 60s. `slurm_continued_rl.sh` exports PROB_HEAD_MODE *above* RUN_NAME so
# the mode can appear in the run tag, which means it is already in the
# environment when preflight runs pytest. `ActorProbReadout.__init__` falls
# back to `head_mode()`, i.e. to that variable, so two tests written to pin
# MEAN-mode behaviour silently became exact-mode tests and failed:
#
#   test_the_hook_is_inert_when_grad_is_enabled
#   test_a_missed_capture_fails_loudly_rather_than_silently
#
# The same suite passed locally, where nothing exports the variable. A test
# whose verdict depends on an inherited export is not a test, and here it cost
# the run: `--dependency=afterok` left both exact-mode jobs
# DependencyNeverSatisfied. So every test starts from a clean PROB_HEAD_*
# environment and any test that wants a mode sets it, explicitly and visibly.
# The list was PROB_HEAD_* only, and that was the bug repeating itself.
#
# Job 266044 -- the first log-score arm ever submitted -- died in this same
# preflight gate at 2 minutes, and job 266045 behind it. The submission
# exports PT_SCORE_RULE=log so the rule appears in the run tag, exactly as
# PROB_HEAD_MODE is exported for the same reason. test_row_outcome.py pinned
# PROB_ARM and PROB_HEAD_MODE and inherited the rule, so `_pt_score_row` took
# the log path, found a row with no resolution, and raised. The suite passed
# locally and under PT_SCORE_RULE=brier, and failed only in the one
# environment that matters.
#
# So this is the whole namespace the code reads, enumerated from the source
# rather than guessed:
#
#   grep -rhoE 'environ(\.get)?\(\s*"(PT_|PROB_|MIX_)[A-Z_0-9]+"' src/ scripts/
#
# PROB_USAGE_OUT is deliberately NOT here: the session fixture above sets it on
# purpose and clearing it per-test would undo that.
PROB_HEAD_ENV = (
    # 2026-11-26: forced marker and on-policy refit (verl09_marker, pt_refit).
    "PT_FORCE_MARKER",
    "PT_STOP_AFTER_THINK",
    "PT_BAN_MARKER",
    "PT_REFIT",
    "PT_REFIT_DIR", "PT_PATHWISE_NORM", "PT_PATHWISE_CENTER", "PT_SFT_PATHWISE",
    "PT_HEAD_PG", "PT_HEAD_SIGMA", "PT_HEAD_CLIP", "PT_HEAD_SEED", "PT_HEAD_PG_CENTER",
    "PT_REFIT_MAX_ROWS",
    "PROB_HEAD_MODE",
    "PROB_HEAD_LOSS_COEFF",
    "PROB_HEAD_ENTROPY_COEFF",
    "PROB_HEAD_LR",
    # Added 2026-10-27 with the mirrored head schedule. Isolated like the
    # rest: left live, a shell that exported PROB_HEAD_LR_SCHEDULE=constant
    # would make the schedule tests pass or fail depending on the operator's
    # environment rather than on the code.
    "PROB_HEAD_LR_SCHEDULE",
    "PROB_HEAD_WD",
    "PROB_HEAD_CLIP",
    "PROB_HEAD_FILE",
    # verl09_marker patches VeRL at import when this is "1"; a shell that
    # exported it would patch nothing locally (no verl) but must not decide
    # what the readout tests see.
    "PT_MARKER_READOUT",
    # Added 2026-11-06 with the market reward sweep. The launcher EXPORTS it
    # so the variant reaches the scorer and appears in the run tag, exactly
    # as PROB_HEAD_MODE and PT_SCORE_RULE are exported for the same reason --
    # and left live it made test_reward_equivalence and test_upstream_bridge
    # compare the SELECTED variant against upstream's rule. 21 failures in
    # the preflight of jobs 300601/300602, after both had staged 16G. The
    # suite passed locally, where nothing exports it. Third time this exact
    # shape has cost a run.
    "PROB_REWARD_KIND",
    # Added 2026-10-27 with HEAD_MODE_REFIT. PROB_REFIT_MAX_ROWS in
    # particular bounds the buffer to under one epoch, so a stray export
    # would quietly change what the refit is allowed to have seen.
    "PROB_REFIT_LAMBDAS",
    "PROB_REFIT_RANKS",
    "PROB_REFIT_MAX_ROWS",
    "PROB_REFIT_MIN_ROWS",
    "PROB_REFIT_MAX_ITER",
    "PROB_REFIT_EVERY",
    # Added with the tied input channel. PROB_INPUT_HEAD in particular is the
    # ON SWITCH for the whole arm: a stray export in an operator's shell would
    # make a baseline job inject a prior, and a missing one would make the
    # input arm train as the baseline with the number deleted. Neither is
    # visible in any output.
    "PROB_INPUT_HEAD",
    # The FITTED channel's artifact, and a second ON SWITCH: requested() is
    # true when either this or PROB_INPUT_HEAD is set, so a stray export here
    # turns the channel on for a baseline job just as surely.
    "PROB_INPUT_FITTED",
    "PROB_INPUT_MARKER",
    "PROB_INPUT_DECIMALS",
    "PROB_INPUT_SCALE",
    "PROB_INPUT_BLANK",
    # the arm itself, and the strictness that decides whether a missing marker
    # is a format failure
    "PROB_ARM",
    "PROB_MARKER_STRICT",
    "PROB_MODEL_DIR",
    "PROB_READOUT_LOG",
    # the scoring rule and its clip -- what cost 266044/266045
    "PT_SCORE_RULE",
    "PT_LOG_CLIP",
    # validation decode policy: leaked once already and killed three jobs
    # (262040/262041/262042) by sharing a CKPT_DIR with a sampling twin
    "PT_VAL_MODE",
    # data shape
    "MIX_RATIO",
    "PT_FORESIGHT_DIR",
    "PT_BASE_MODEL",
    "PT_DURABLE_LOCAL",
    "PT_RUN_NAME",
)


@pytest.fixture(autouse=True)
def _clean_prob_head_env(monkeypatch):
    for name in PROB_HEAD_ENV:
        monkeypatch.delenv(name, raising=False)
