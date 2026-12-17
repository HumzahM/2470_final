"""Every GPU job that we actually run must sample its own utilisation.

Measured 2026-10-27, after being asked whether utilisation was near 100%:

    SFT / warmstart  8 GPU  4-7h    97.6-98.7%  (sft phase 98.2-99.6%)
    RL               4 GPU  days    97.4%       (all four balanced)
    eval             1 GPU  40min   90.8%
    fithead          1 GPU  25min   88.8-91.8%
    bfmt             1 GPU  18min   81.0%
    fitinput         1 GPU  30min   NOT MEASURED

`slurm_fit_input.sh` SOURCED gpu_util.sh and never called it, so the job type
hypothesis A is being decided on was the only GPU job in the tree running
unmeasured. Sourcing a library is not using it, and nothing caught that.

The exemptions below are listed rather than silently skipped, so adding
instrumentation stays a visible debt instead of an invisible one. There are
three kinds and they are not interchangeable: scripts that have never run,
scripts that predate the convention and owe instrumentation, and scripts
whose utilisation is meaningless because they are not workloads at all.
"""

from __future__ import annotations

import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
PYTHIA = REPO / "pythia"

#: GPU launchers that have never been run, so measuring them buys nothing yet.
NEVER_RUN: set[str] = set()

#: Jobs whose GPU utilisation is MEANINGLESS BY DESIGN, as opposed to unknown.
#: These are not workloads: they load a model, assert something about it, and
#: exit. A utilisation table on one would report the cost of a 16 GB load and
#: say nothing about whether a GPU was wasted, because there is no work being
#: starved. Kept separate from NEVER_RUN -- which means exactly what it says
#: -- so neither list has to lie about the other's members.
NOT_A_WORKLOAD = {
    # A chain: it only runs slurm_sft_verl09.sh, slurm_eval_market.sh,
    # slurm_head_probe_study.sh and slurm_rl_verl09.sh in turn, each of which
    # samples its own utilisation.
    "slurm_base_chain.sh",
    # Likewise: SFTs, val evals and one head probe in turn.
    "slurm_coef_select.sh",
    # A copy, then slurm_head_probe_study.sh, which samples its own.
    "slurm_query_study.sh",
}

#: Ran before the instrumentation convention existed. Debt, not exemption:
#: each should gain util_start/util_wait/util_report when next touched.
LEGACY_UNMEASURED: set[str] = set()

GPU_LAUNCHERS = sorted(
    p.name for p in PYTHIA.glob("slurm_*.sh")
    if "--gres=gpu" in p.read_text()
)


def test_there_are_gpu_launchers_to_check():
    assert len(GPU_LAUNCHERS) >= 5, GPU_LAUNCHERS


@pytest.mark.parametrize("name", GPU_LAUNCHERS)
def test_gpu_job_samples_its_utilisation(name):
    if name in NEVER_RUN or name in LEGACY_UNMEASURED or name in NOT_A_WORKLOAD:
        pytest.skip(f"{name} is exempt; see the lists in this module")
    t = (PYTHIA / name).read_text()
    for call in ("util_start", "util_report"):
        assert call in t, (
            f"{name} requests a GPU but never calls {call}, so its "
            "utilisation is unknown and a half-idle job looks identical to a "
            "saturated one"
        )


@pytest.mark.parametrize("name", GPU_LAUNCHERS)
def test_calling_the_library_requires_sourcing_it(name):
    """THE MIRROR OF THE TEST BELOW, and the gap it left.

    That one catches "sourced, never called". This catches "called, never
    sourced", which is worse: a missing shell function is not fatal under
    `set -uo pipefail`, so the launcher keeps going. slurm_sample_belief
    _reasoning.sh gained util_start/util_wait/util_report in 3441283 without
    the source line, passed every check here because the CALLS were present,
    and the first job to run it -- 316370 -- printed three "command not
    found" lines, orphaned the python it had already launched with `&`, and
    exited 127 as "no usable output" after reserving an H100 for a minute.
    """
    t = (PYTHIA / name).read_text()
    called = [c for c in ("util_start", "util_wait", "util_report")
              if c in t]
    if not called:
        pytest.skip(f"{name} calls no util_* function")
    assert "gpu_util.sh" in t, (
        f"{name} calls {', '.join(called)} but never sources gpu_util.sh. "
        "A missing shell function is not fatal under `set -uo pipefail`, so "
        "the job runs on and fails in a way that looks like the workload's "
        "problem rather than the launcher's"
    )


@pytest.mark.parametrize("name", GPU_LAUNCHERS)
def test_sourcing_the_library_is_not_mistaken_for_using_it(name):
    """The exact failure in slurm_fit_input.sh: sourced, never called."""
    t = (PYTHIA / name).read_text()
    if "gpu_util.sh" not in t:
        pytest.skip(f"{name} does not source gpu_util.sh")
    assert "util_start" in t, (
        f"{name} sources gpu_util.sh but never calls util_start -- the "
        "library is loaded and unused, which reads as instrumented"
    )


def test_util_start_is_always_given_a_log_directory():
    """`util_start` is `UTIL_LOG_DIR="${1:?util_start needs a log directory}"`,
    so calling it bare aborts the function, leaves every UTIL_* variable
    unset, and under `set -u` the following util_wait takes the script down --
    killing the child it had just launched. Job 298794 died in two seconds
    with no output from its python at all, and `2>/dev/null` had hidden the
    one message that explained it.
    """
    import pathlib
    import re
    bad = []
    for path in sorted((pathlib.Path(__file__).resolve().parents[1]
                        / "pythia").glob("slurm_*.sh")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            m = re.search(r"\butil_start\b(.*)$", line)
            if m and not re.match(r'\s+["$]', m.group(1)):
                bad.append(f"{path.name}:{n}: {line.strip()}")
    assert not bad, (
        "util_start called with no log directory:\n  " + "\n  ".join(bad))
