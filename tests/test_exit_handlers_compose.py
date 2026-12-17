"""`trap cmd EXIT` REPLACES the previous EXIT trap. Silently.

    mine() { echo "MINE RAN"; }
    trap mine EXIT
    trap 'echo UTIL RAN' EXIT     # -> only "UTIL RAN" ever prints

and util_start() in gpu_util.sh did exactly that second line. So every script
that registered its archive BEFORE calling util_start had it thrown away:

  slurm_continued_rl.sh      trap pt_archive_run EXIT/TERM/INT, then
                             util_start  <- the 125-GPU-hour job
  slurm_fit_input.sh         trap pt_push_out EXIT/TERM/INT, then util_start
  slurm_relevance_scale.sh   trap _archive EXIT, then util_start

while slurm_eval_market.sh, which had the order right, clobbered util_stop
instead and left a stray nvidia-smi for the next job on the node.

Neither direction is visible. The job completes, exit 0, and the only symptom
is that nothing reached the durable tier. Array 299049's eight shards each
judged ~86,000 pairs at 91.7% mean GPU utilisation, COMPLETED 0:0, and
pushed nothing.

The fix is not a rule about ordering. This directory is full of invariants
that were reintroduced by the next edit -- see
test_slurm_staging_order.py's docstring, three times for one of them -- so
registration composes instead and ordering stops mattering.
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
PATHS_SH = REPO / "pythia" / "lib" / "paths.sh"
GPU_UTIL_SH = REPO / "pythia" / "lib" / "gpu_util.sh"
SLURM = sorted((REPO / "pythia").glob("slurm_*.sh"))


def bash(snippet: str):
    return subprocess.run(["bash", "-c", snippet], capture_output=True,
                          text=True)


# --- the premise -------------------------------------------------------

def test_a_bare_exit_trap_really_does_replace_the_previous_one():
    """The whole file rests on this, so it is measured rather than asserted
    from memory."""
    r = bash('f() { echo FIRST; }; trap f EXIT; trap "echo SECOND" EXIT')
    assert "SECOND" in r.stdout
    assert "FIRST" not in r.stdout


# --- the registry ------------------------------------------------------

def test_handlers_compose():
    r = bash(f'. "{PATHS_SH}"; pt_on_exit "echo A"; pt_on_exit "echo B"')
    assert "A" in r.stdout and "B" in r.stdout


def test_handlers_run_last_registered_first():
    """LIFO. A job registers the sampler first and its archive second, and
    the archive wants to run while the trace is still being written."""
    r = bash(f'. "{PATHS_SH}"; pt_on_exit "echo first"; pt_on_exit "echo second"')
    out = [l for l in r.stdout.split() if l in ("first", "second")]
    assert out == ["second", "first"]


def test_the_exit_status_survives_the_handlers():
    """A handler that succeeds must not turn a failed job into a passing
    one, and `pt_push || true` is a handler that always succeeds."""
    r = bash(f'. "{PATHS_SH}"; pt_on_exit "echo pushed"; exit 7')
    assert r.returncode == 7
    assert "pushed" in r.stdout


def test_a_failing_handler_does_not_prevent_the_others():
    r = bash(f'. "{PATHS_SH}"; pt_on_exit "echo kept"; '
             'pt_on_exit "false"; exit 0')
    assert "kept" in r.stdout


def test_a_signal_runs_the_handlers_through_the_exit_trap():
    """pt_on_exit installs `exit 143` on TERM rather than repeating the
    handler list, because a signal trap that exits makes bash run the EXIT
    trap. Naming the archive in both places is what made the bare EXIT trap
    look correct while it was being replaced."""
    r = bash(f'. "{PATHS_SH}"; pt_on_exit "echo archived"; '
             'kill -TERM $$; sleep 5')
    assert "archived" in r.stdout
    assert r.returncode == 143


def test_pt_on_exit_needs_a_command():
    r = bash(f'. "{PATHS_SH}"; pt_on_exit; echo rc=$?')
    assert "rc=0" not in r.stdout


def test_the_registry_installs_one_trap_not_several():
    r = bash(f'. "{PATHS_SH}"; pt_on_exit "true"; pt_on_exit "true"; '
             'pt_on_exit "true"; trap -p EXIT')
    assert r.stdout.count("_pt_run_exit_handlers") == 1


# --- util_start no longer clobbers -------------------------------------

def test_util_start_registers_through_the_registry():
    body = GPU_UTIL_SH.read_text()
    start = body.index("util_start() {")
    end = body.index("util_stop() {")
    assert "pt_on_exit util_stop" in body[start:end]


def test_util_start_keeps_a_fallback_for_standalone_sourcing():
    """Every script in pythia/ sources paths.sh first, so this is a net and
    not a path anyone takes -- but a sampler that is never stopped outlives
    the job and the next one inherits it."""
    body = GPU_UTIL_SH.read_text()
    start = body.index("util_start() {")
    end = body.index("util_stop() {")
    seg = body[start:end]
    assert "declare -F pt_on_exit" in seg
    assert "WARNING" in seg


def test_every_gpu_util_consumer_sources_paths_first():
    for path in SLURM:
        text = path.read_text()
        if "gpu_util.sh" not in text:
            continue
        assert "paths.sh" in text, f"{path.name} sources gpu_util without paths"
        assert text.index("paths.sh") < text.index("gpu_util.sh"), (
            f"{path.name} sources gpu_util.sh before paths.sh, so "
            "pt_on_exit does not exist yet"
        )


# --- no script may use a bare EXIT trap --------------------------------

#: `trap <something> EXIT`, as a command rather than inside a comment.
BARE_EXIT_TRAP = re.compile(r'^\s*trap\s+\S.*\bEXIT\b')


@pytest.mark.parametrize("path", SLURM, ids=lambda p: p.name)
def test_no_slurm_script_sets_a_bare_exit_trap(path):
    lines = [l for l in path.read_text().splitlines()
             if not l.lstrip().startswith("#")]
    bad = [l.strip() for l in lines if BARE_EXIT_TRAP.search(l)]
    assert not bad, (
        f"{path.name} sets a bare EXIT trap:\n  " + "\n  ".join(bad)
        + "\nA bare `trap ... EXIT` REPLACES util_start's and is replaced BY "
          "it, depending on the order -- both directions lose something and "
          "neither says so. Use pt_on_exit."
    )


def test_the_libraries_do_not_set_a_bare_exit_trap_either():
    """gpu_util.sh is where this started. Its one remaining bare trap is the
    standalone-sourcing fallback, which only runs when pt_on_exit is absent
    and so cannot clobber anything registered through it."""
    body = GPU_UTIL_SH.read_text()
    lines = [l for l in body.splitlines()
             if not l.lstrip().startswith("#")]
    traps = [l.strip() for l in lines if BARE_EXIT_TRAP.search(l)]
    assert len(traps) <= 1, f"more than the fallback: {traps}"
    if traps:
        i = body.index(traps[0])
        guard = body.index("declare -F pt_on_exit")
        assert guard < i, "the bare trap is not inside the fallback branch"
