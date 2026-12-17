"""The suite's verdict must not depend on the submitting shell's exports.

This bug has now cost jobs twice, the same shape each time:

  257801  PROB_HEAD_MODE is exported above RUN_NAME so the mode can appear in
          the run tag. Two tests written to pin mean-mode behaviour silently
          became exact-mode tests and failed in preflight. --dependency=afterok
          then left both dependent jobs DependencyNeverSatisfied.

  266044  PT_SCORE_RULE=log is exported for the same reason. test_row_outcome
          pinned PROB_ARM and PROB_HEAD_MODE but inherited the rule, so
          _pt_score_row took the log path, met a row with no resolution, and
          raised. The first log-score arm ever submitted died at 2 minutes in
          its own gate, and 266045 behind it.

The fix after 257801 covered PROB_HEAD_* only, so the second occurrence was
not prevented by it. What prevents a third is not a longer list -- it is a
test that NOTICES when the code grows a new variable the list does not cover.
"""

from __future__ import annotations

import os
import pathlib
import re

import conftest

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: Variables the code reads that are deliberately NOT isolated, each with a
#: reason. Anything else must be in conftest.PROB_HEAD_ENV.
INTENTIONALLY_LIVE = {
    # set on purpose by the session fixture; clearing it per-test would undo
    # the usage-logging it exists to configure
    "PROB_USAGE_OUT",
}

_ENV_READ = re.compile(
    r'environ(?:\.get)?\(\s*"((?:PT_|PROB_|MIX_)[A-Z_0-9]+)"'
)

#: A read through a NAMED CONSTANT, which the literal pattern above cannot
#: see. prob_token.market_rewards does
#:
#:     ENV_VAR = "PROB_REWARD_KIND"
#:     ...
#:     os.environ.get(ENV_VAR, "")
#:
#: which is better style -- the name is exported and documented -- and it
#: evaded this guard completely. PROB_REWARD_KIND went unisolated and cost
#: jobs 300601/300602 their preflight after both had staged 16G. So the
#: detector resolves one level of indirection: an ALL-CAPS constant assigned a
#: PT_/PROB_/MIX_ string counts as read if the constant appears in an environ
#: call in the same file.
_ENV_CONST = re.compile(
    r'^([A-Z][A-Z_0-9]*)\s*=\s*"((?:PT_|PROB_|MIX_)[A-Z_0-9]+)"', re.M
)


def _vars_the_code_reads() -> set[str]:
    found = set()
    for sub in ("src", "scripts"):
        for path in (ROOT / sub).rglob("*.py"):
            text = path.read_text()
            found |= set(_ENV_READ.findall(text))
            for const, value in _ENV_CONST.findall(text):
                if re.search(rf'environ(?:\.get)?\(\s*{const}\b', text):
                    found.add(value)
    return found


def test_every_variable_the_code_reads_is_isolated_or_excused():
    """The guard that generalises.

    Adding a new PT_/PROB_ knob to the code without adding it here makes the
    suite's verdict depend on whoever exported it. This fails at that moment
    rather than in a preflight gate on the cluster.
    """
    read = _vars_the_code_reads()
    assert read, "the detector found nothing, so it is broken"
    isolated = set(conftest.PROB_HEAD_ENV) | INTENTIONALLY_LIVE
    missing = sorted(read - isolated)
    assert not missing, (
        "these are read by the code but neither isolated in "
        f"conftest.PROB_HEAD_ENV nor excused in INTENTIONALLY_LIVE: {missing}"
    )


def test_the_two_variables_that_actually_cost_jobs_are_isolated():
    """Named explicitly, so a careless edit to the tuple is loud."""
    for name in ("PROB_HEAD_MODE", "PT_SCORE_RULE", "PT_VAL_MODE"):
        assert name in conftest.PROB_HEAD_ENV, name


def test_the_fixture_actually_clears_them():
    """The list is only worth having if the autouse fixture applies. This test
    runs under that fixture, so the variables must be absent even when the
    submitting shell exported them."""
    for name in conftest.PROB_HEAD_ENV:
        assert name not in os.environ, (
            f"{name} survived into a test; the autouse fixture did not apply"
        )


def test_the_isolation_list_has_no_duplicates():
    assert len(conftest.PROB_HEAD_ENV) == len(set(conftest.PROB_HEAD_ENV))
