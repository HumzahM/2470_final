"""Every script and shell script in the repo must at least compile.

Why this file exists
--------------------
Array 254554 lost eight GPU jobs to this, three seconds each:

    SyntaxError: keyword argument repeated: max_model_len

The patch that caused it was "verified" with ``ast.parse``, which **does not
catch repeated keyword arguments** -- that check is done by the compiler, not
the parser:

    >>> ast.parse("f(a=1, a=2)")      # no error
    >>> compile("f(a=1, a=2)", ...)   # SyntaxError

``ast.parse`` had been the syntax check for every script edit in this project,
so the blind spot was repo-wide. The test suite never covered it either, because
nothing imports the scripts: they are entry points, so a syntax error in one is
invisible until a cluster job runs it -- and on this cluster that costs an
allocation and shows up as a low-utilisation incident.

This is cheap enough to run on every commit and would have caught it locally.
"""

from __future__ import annotations

import pathlib
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]

PY_FILES = sorted(
    p for d in ("scripts", "src", "pythia", "tests")
    for p in (REPO / d).rglob("*.py")
    if "__pycache__" not in p.parts
)
SH_FILES = sorted(
    p for d in ("scripts", "pythia")
    for p in (REPO / d).rglob("*.sh")
)


@pytest.mark.parametrize("path", PY_FILES, ids=lambda p: str(p.relative_to(REPO)))
def test_python_file_compiles(path):
    """compile(), not ast.parse(). The difference is the whole point."""
    source = path.read_text()
    try:
        compile(source, str(path), "exec")
    except SyntaxError as exc:
        pytest.fail(f"{path.relative_to(REPO)}:{exc.lineno}: {exc.msg}")


def test_the_check_would_have_caught_the_bug_that_motivated_it():
    """A regression test on the TEST, since its value depends on this gap."""
    import ast

    bad = "LLM(model='m', max_model_len=1, max_model_len=2)"
    ast.parse(bad)  # does not raise -- this is the blind spot
    with pytest.raises(SyntaxError, match="keyword argument repeated"):
        compile(bad, "<t>", "exec")


@pytest.mark.skipif(not SH_FILES, reason="no shell scripts")
@pytest.mark.parametrize("path", SH_FILES, ids=lambda p: str(p.relative_to(REPO)))
def test_shell_script_parses(path):
    """`bash -n`, for the same reason: SLURM scripts are entry points too, and
    a syntax error in one surfaces as a failed allocation."""
    result = subprocess.run(["bash", "-n", str(path)],
                            capture_output=True, text=True)
    assert result.returncode == 0, (
        f"{path.relative_to(REPO)}: {result.stderr.strip()}")
