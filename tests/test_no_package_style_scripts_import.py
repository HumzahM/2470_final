"""No test may import `scripts.X` as a package.

Job 293572 died in preflight three minutes in with

    tests/test_select_news.py:22: from scripts.select_news import (...)
    ModuleNotFoundError: No module named 'scripts.select_news'

On pythia the name `scripts` is owned by `upstream/futuresim/scripts`, which
is on sys.path and contains no select_news. The import therefore resolved the
PACKAGE and failed on the SUBMODULE -- and because it sat at module level it
failed during COLLECTION, which aborts the entire suite rather than failing
one test. The preflight gate then refused the job.

It passed locally only because `python -m pytest` from the repo root puts the
repo root on sys.path ahead of upstream. So a green local suite is not
evidence here, which is what makes this a static check rather than a runtime
one: the convention has to hold in the environment that does NOT have the
repo root first.

The repo's working convention, already used by test_fits_in_wall and
test_match_news, is to insert `scripts/` on sys.path and import the FLAT
module. This test pins that convention for every test file.
"""

from __future__ import annotations

import pathlib
import re

TESTS = pathlib.Path(__file__).resolve().parent
PATTERN = re.compile(r"^\s*(?:from\s+scripts\.|import\s+scripts\.)", re.M)


def test_no_test_file_imports_scripts_as_a_package():
    offenders = {}
    for path in sorted(TESTS.glob("test_*.py")):
        if path.name == pathlib.Path(__file__).name:
            continue
        hits = [m.group(0).strip()
                for m in PATTERN.finditer(path.read_text())]
        if hits:
            offenders[path.name] = hits
    assert not offenders, (
        "these import `scripts.X` as a package, which resolves to "
        "upstream/futuresim/scripts on the cluster and aborts collection: "
        f"{offenders}. Insert `scripts/` on sys.path and import the flat "
        "module instead."
    )


def test_the_detector_would_actually_catch_it():
    """A regex that matches nothing makes the test above vacuous."""
    assert PATTERN.search("from scripts.select_news import redact")
    assert PATTERN.search("    import scripts.match_news as mn")
    assert PATTERN.search("from scripts.fits_in_wall import costs_for")
    # And must not fire on the correct form, or it would forbid the fix.
    assert not PATTERN.search("from select_news import redact")
    assert not PATTERN.search("sys.path.insert(0, str(REPO / 'scripts'))")


