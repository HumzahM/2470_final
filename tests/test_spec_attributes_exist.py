"""Nothing may read a ProbTokenSpec attribute the spec does not have.

Two arms of the ten-arm sweep died on this, one after the other, each after
staging 16 GB and five minutes of a 48-hour allocation:

    300732  ImportError: cannot import name 'native_probability'
    300733  AttributeError: 'ProbTokenSpec' object has no attribute 'n_buckets'

Removing the bucket scheme deleted the field. The whole suite passed both
times -- locally and in the cluster venv -- and so did
tests/test_scripts_compile.py and (for 300733)
tests/test_scripts_import.py, because the reference was inside
``check_warmstart``, a function that needs a warm-start directory on disk to
reach. There is no laptop-side way to RUN it, so running more code is not the
answer here.

A STATIC check is. ProbTokenSpec is a dataclass with a closed set of fields,
properties and methods, so every ``<name>.<attr>`` where ``<name>`` is a spec
can be resolved at parse time -- including in branches that need a GPU, a
checkpoint or a 700 MB jsonl to reach. That is the whole point: this catches
the sites the test suite cannot execute.

Scope is resolved by ASSIGNMENT, not by name. The first version treated any
variable called `spec` as a ProbTokenSpec and produced 20 false positives in
one run, almost all of them `importlib.util.spec_from_file_location(...)`
followed by `spec.loader`. A lint that cries wolf gets deleted, so a name is
only checked when the same file assigns it from `ProbTokenSpec(...)`, or when
it is the module-level `MARKER_SPEC`.
"""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from prob_token.tokenizer import MARKER_SPEC, ProbTokenSpec  # noqa: E402

#: Always a spec, wherever it appears.
GLOBAL_SPEC_NAMES = {"MARKER_SPEC"}


def spec_names_in(tree: ast.AST) -> set[str]:
    """Names this module assigns from ``ProbTokenSpec(...)``, plus the global.

    Covers `x = ProbTokenSpec(...)`, `x: ProbTokenSpec = ...` and
    `for x in [ProbTokenSpec(...)]`-style targets only as far as a direct
    call; anything cleverer is left alone rather than guessed at.
    """
    names = set(GLOBAL_SPEC_NAMES)
    for node in ast.walk(tree):
        value = getattr(node, "value", None)
        is_spec_call = (isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Name)
                        and value.func.id == "ProbTokenSpec")
        if isinstance(node, ast.Assign) and is_spec_call:
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign):
            ann = node.annotation
            if isinstance(node.target, ast.Name) and (
                    is_spec_call
                    or (isinstance(ann, ast.Name) and ann.id == "ProbTokenSpec")
                    or (isinstance(ann, ast.Constant)
                        and ann.value == "ProbTokenSpec")):
                names.add(node.target.id)
        elif isinstance(node, ast.arg):
            ann = node.annotation
            if (isinstance(ann, ast.Name) and ann.id == "ProbTokenSpec") or (
                    isinstance(ann, ast.Constant)
                    and ann.value == "ProbTokenSpec"):
                names.add(node.arg)
    return names

FILES = sorted(
    [p for p in (REPO / "src").rglob("*.py")]
    + [p for p in (REPO / "scripts").rglob("*.py")]
    + [p for p in (REPO / "tests").rglob("*.py")]
)


def _allowed() -> set[str]:
    """Every attribute a ProbTokenSpec actually answers to."""
    names = {f.name for f in dataclasses.fields(ProbTokenSpec)}
    names |= {n for n in dir(MARKER_SPEC) if not n.startswith("__")}
    return names


def test_the_allowed_set_is_not_accidentally_everything():
    """A guard on the guard: if _allowed() ever returned a huge set the lint
    below would pass vacuously."""
    allowed = _allowed()
    assert "marker" in allowed and "scheme" in allowed and "all_tokens" in allowed
    assert "n_buckets" not in allowed, (
        "n_buckets is back on the spec; if that is deliberate, the bucket "
        "scheme's output-token count and the TARGET grid are different "
        "things and must not share a name again"
    )
    assert len(allowed) < 60, f"{len(allowed)} attributes is not a closed set"


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(REPO)))
def test_no_file_reads_a_missing_spec_attribute(path):
    allowed = _allowed()
    tree = ast.parse(path.read_text(), filename=str(path))
    names = spec_names_in(tree)
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        base = node.value
        if not isinstance(base, ast.Name) or base.id not in names:
            continue
        if node.attr in allowed:
            continue
        bad.append((node.lineno, f"{base.id}.{node.attr}"))
    assert not bad, (
        f"{path.relative_to(REPO)} reads attributes a ProbTokenSpec does not "
        "have. A cluster job finds this out after staging:\n"
        + "\n".join(f"  line {n}: {a}" for n, a in bad)
    )
