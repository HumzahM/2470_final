"""No test may import its siblings through a top-level ``tests`` package.

RL job 318262 was refused by its own unit-test preflight after four minutes
on a reserved eight-GPU node:

    ImportError while importing test module tests/test_fitted_channel_plumbing.py
    ModuleNotFoundError: No module named 'tests.test_market_sft'

The import worked locally and not in the cluster venv. There is no
tests/__init__.py, so `from tests.x import y` resolves only when the
repository root happens to be on sys.path AND nothing else owns the name
`tests` -- two facts about how pytest was invoked and what else is
installed, neither of which is a fact about this repository.

The suite is the gate in front of every staged arm (see the memory rule:
local suite green is not cluster green). An import that depends on the
invocation makes that gate fail exactly where it is most expensive.

The fix is to put the tests directory on sys.path and import the module
directly, which works under both invocations and cannot be shadowed by an
installed package of the same name.
"""

from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = sorted(ROOT.glob("tests/test_*.py"))

BAD = re.compile(r"^\s*(?:from\s+tests[\s.]|import\s+tests\b)", re.M)


def test_there_are_tests_to_check():
    assert len(FILES) > 50, len(FILES)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_test_imports_through_a_tests_package(path):
    src = path.read_text()
    code = "\n".join(l.split("#")[0] for l in src.splitlines())
    m = BAD.search(code)
    assert not m, (
        f"{path.name} imports through a top-level 'tests' package "
        f"({m.group(0).strip()!r}). Put ROOT/'tests' on sys.path and import "
        "the module by name instead -- this exact import cost RL job 318262."
    )


def test_the_repo_has_no_tests_package_to_import_from():
    """If this ever gains an __init__.py the rule above can be revisited.

    Until then the absence is the reason the import is fragile, so it is
    worth stating rather than leaving as an implicit assumption.
    """
    assert not (ROOT / "tests" / "__init__.py").exists()
