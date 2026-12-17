"""No SLURM script may reference a variable above the line that assigns it.

These scripts run under `set -u`, so a reference above its assignment is a
fatal runtime error -- and `bash -n` does NOT catch it, because it is a parse
check and this is a runtime property. The failure arrives as

    line 87: TRAIN_PARQUET: unbound variable

one second into an allocated 8-GPU job.

That is the fourth submission lost to a one-line ordering mistake in the same
file (254644, 254647-9, 254650-2), each after `bash -n` reported the script
fine. Moving a block that defines a variable is exactly the edit that causes
it, and reviewing for it clearly does not work.

Deliberately conservative: it only flags a *bare* reference, so anything with a
default (``${X:-y}``), an existence test (``${X:?}``) or a substitution
(``${X#...}``) is ignored, as are environment and SLURM variables and the names
the sourced libraries define.
"""

from __future__ import annotations

import pathlib
import re

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
SLURM = sorted((REPO / "pythia").glob("*.sh"))

#: Set by the shell, SLURM, or the libraries these scripts source.
EXTERNAL = {
    "HOME", "USER", "PATH", "PWD", "SHELL", "HOSTNAME", "LD_LIBRARY_PATH",
    "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "BASH_SOURCE", "PIPESTATUS", "RANDOM",
    # pythia/lib/paths.sh
    "LAB", "REPO", "DURABLE", "BLL01_HOST", "MARKER_DIR", "VENV",
    # pythia/lib/gpu_util.sh
    "UTIL_LOG", "UTIL_PID",
}

#: An assignment ANYWHERE in the line, not just at its start: `cmd && RC=0 ||
#: RC=$?` assigns RC, and a start-anchored pattern misses it and then reports
#: every earlier use as a false positive.
ASSIGN = re.compile(
    r'(?:^|[;&|]\s*|\bthen\s+|\belse\s+|\bdo\s+)'
    r'(?:export\s+|local\s+|declare\s+-\w+\s+)?([A-Z_][A-Z0-9_]*)='
    r'|^\s*for\s+([A-Z_][A-Z0-9_]*)\s+in\b'
    r'|^\s*mapfile\s+(?:-\w+\s+)*([A-Z_][A-Z0-9_]*)\b'
    r'|^\s*read\s+(?:-\w+\s+)*([A-Z_][A-Z0-9_]*)\b'
)
#: ${NAME} with no default, test or substitution following the name.
BARE_REF = re.compile(r'\$\{([A-Z_][A-Z0-9_]*)\}')


@pytest.mark.parametrize("path", SLURM, ids=lambda p: p.name)
def test_no_variable_is_used_before_it_is_assigned(path):
    lines = path.read_text().splitlines()

    first_assign: dict[str, int] = {}
    for i, line in enumerate(lines):
        for m in ASSIGN.finditer(line):
            name = next(g for g in m.groups() if g)
            first_assign.setdefault(name, i)

    problems = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        for name in BARE_REF.findall(line):
            if name in EXTERNAL or name.startswith("SLURM"):
                continue
            assigned = first_assign.get(name)
            if assigned is None:
                continue          # external or set by a sourced library
            if i < assigned:
                problems.append(
                    f"  line {i + 1}: ${{{name}}} used, but assigned at "
                    f"line {assigned + 1}\n      {stripped[:90]}")

    assert not problems, (
        f"{path.name} references variables above their assignment. These run "
        f"under `set -u`, so each is a fatal runtime error that `bash -n` does "
        f"not catch:\n" + "\n".join(problems))
