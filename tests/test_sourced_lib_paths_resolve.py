"""Every `source "${VAR}/..."` must use a VAR the script itself assigns.

Job 294762 staged 16G of model and then died on

    slurm_script: line 85: _PT_LIB: unbound variable

because slurm_eval_market.sh sourced "${_PT_LIB}/gpu_util.sh" while its
header -- copied from slurm_eval_belief.sh -- defines PYTHIA_DIR instead.
_PT_LIB is assigned by each CALLER (slurm_eval.sh and slurm_merge_ckpt.sh
each set it); paths.sh does not export it. Under `set -u` that is fatal.

`bash -n` does not catch this: the syntax is valid and the variable is only
unbound at RUN time, which here means after the expensive staging step. So
it needs a static check on the names.
"""

from __future__ import annotations

import pathlib
import re

import pytest

PYTHIA = pathlib.Path(__file__).resolve().parents[1] / "pythia"

#: `source "${X}/y.sh"` or `. "${X}/y.sh"`
SOURCE_VAR = re.compile(
    r'^\s*(?:source|\.)\s+"\$\{(\w+)(?::-[^}]*)?\}/', re.M)
#: `X=`, `export X=`, `local X=`, or `read X` -- any assignment form used here.
def _assigned(text: str) -> set[str]:
    names = set(re.findall(r'^\s*(?:export\s+|local\s+)?(\w+)=', text, re.M))
    names |= set(re.findall(r'^\s*(\w+)="?\$\{', text, re.M))
    return names

#: Set by slurm itself or the environment, not by the script.
AMBIENT = {"HOME", "USER", "PWD", "SLURM_SUBMIT_DIR", "SLURM_JOB_ID"}

SCRIPTS = sorted(PYTHIA.glob("slurm_*.sh")) + sorted(PYTHIA.glob("*.sh"))


def test_there_are_scripts_to_check():
    """A glob that matches nothing would make this file vacuous."""
    assert len(SCRIPTS) >= 10, [p.name for p in SCRIPTS]
    assert any(SOURCE_VAR.search(p.read_text()) for p in SCRIPTS), (
        "no script sources a lib via a variable; the regex is probably wrong"
    )


def _assigned_with_sourced_libs(path: pathlib.Path) -> set[str]:
    """Names the script sets, plus those its sourced libs set.

    run_pipeline.sh sources lib/common.sh -- which defines PYTHIA_DIR via
    BASH_SOURCE -- and only then uses "${PYTHIA_DIR}/lib/sync.sh". That is
    correct, so the detector has to follow one level of sourcing or it
    reports working scripts. One level is enough: the libs here source each
    other only through paths already resolved.
    """
    text = path.read_text()
    names = _assigned(text)
    # Must tolerate quotes INSIDE the path expression: run_pipeline.sh writes
    # source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
    for lib in re.findall(r'(?:^|\n)\s*(?:source|\.)\s+[^\n]*?lib/(\w+\.sh)',
                          text):
        f = PYTHIA / "lib" / lib
        if f.is_file():
            names |= _assigned(f.read_text())
    return names


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_sourced_paths_use_a_variable_the_script_sets(path):
    text = path.read_text()
    assigned = _assigned_with_sourced_libs(path) | AMBIENT
    missing = sorted({m.group(1) for m in SOURCE_VAR.finditer(text)}
                     - assigned)
    assert not missing, (
        f"{path.name} sources a library via {missing}, which it never "
        "assigns. Under `set -u` that is fatal at RUN time -- job 294762 "
        "died this way AFTER staging 16G. Use a name the script defines."
    )


def test_the_detector_catches_the_real_bug():
    """Pinned against the exact failing line, so the check is not vacuous."""
    bad = 'PYTHIA_DIR="${HOME}/x"\nsource "${_PT_LIB}/gpu_util.sh"\n'
    names = {m.group(1) for m in SOURCE_VAR.finditer(bad)}
    assert names == {"_PT_LIB"}
    assert "_PT_LIB" not in _assigned(bad)
    assert "PYTHIA_DIR" in _assigned(bad)


def test_the_detector_accepts_the_fix():
    good = 'PYTHIA_DIR="${HOME}/x"\nsource "${PYTHIA_DIR}/lib/gpu_util.sh"\n'
    names = {m.group(1) for m in SOURCE_VAR.finditer(good)}
    assert names <= _assigned(good) | AMBIENT


