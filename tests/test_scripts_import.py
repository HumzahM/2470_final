"""Every script must IMPORT, not merely compile.

tests/test_scripts_compile.py exists because `ast.parse` missed a repeated
keyword argument and cost array 254554 eight GPU jobs. Its own docstring names
the remaining gap: "nothing imports the scripts: they are entry points, so a
syntax error in one is invisible until a cluster job runs it".

Compiling does not resolve an import. Job 300732 -- the first arm of the
ten-arm reward sweep to reach a node -- proved what that costs:

    File "scripts/preflight_checks.py", line 200, in check_reward_equivalence
        from prob_token.upstream_bridge import native_probability, serialize_for_upstream
    ImportError: cannot import name 'native_probability'
    FATAL: pre-flight

Removing the bucket scheme deleted both names. The whole test suite passed,
locally and in the cluster venv, because nothing in it imports
preflight_checks.py -- and the import was inside a function, so even importing
the module would not have caught that one. slurm_continued_rl.sh runs the
suite AND the pre-flight; the test-suite gate I added to protect the queue
only covered the first.

Two scripts were broken the same way and had not been run yet:
prepare_arm_checkpoints.py and verify_warmstart.py, both on dead imports of
symbols the removal deleted.

WHY A SINGLE SUBPROCESS. One per script would pay for torch ~70 times. These
are entry points guarded by `if __name__ == "__main__"`, so importing them
runs only module scope; the subprocess keeps that out of the test session's
own sys.modules and sys.path, where a script's top-level `sys.path.insert`
would otherwise leak into every later test.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = sorted((REPO / "scripts").glob("*.py"))

_PROBE = r'''
import importlib, json, pathlib, sys, warnings
warnings.filterwarnings("ignore")
repo = pathlib.Path(sys.argv[1])
sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
bad = {}
for name in sys.argv[2:]:
    try:
        importlib.import_module(name)
    except BaseException as exc:
        bad[name] = f"{type(exc).__name__}: {exc}"
print("@@RESULT@@" + json.dumps(bad))
'''


def test_every_script_imports():
    assert SCRIPTS, "no scripts found; the glob is wrong"
    r = subprocess.run(
        [sys.executable, "-c", _PROBE, str(REPO),
         *[f.stem for f in SCRIPTS]],
        capture_output=True, text=True, cwd=str(REPO), timeout=900)
    marker = "@@RESULT@@"
    assert marker in r.stdout, (
        "the probe did not report:\n" + r.stdout[-3000:] + r.stderr[-3000:]
    )
    bad = json.loads(r.stdout.rsplit(marker, 1)[1].splitlines()[0])
    assert not bad, (
        f"{len(bad)} of {len(SCRIPTS)} scripts do not import. A cluster job "
        "finds this out after staging:\n"
        + "\n".join(f"  {n}: {e}" for n, e in sorted(bad.items()))
    )


# --------------------------------------------------------------------------- #
# Imports NESTED inside functions, which importing the module never reaches
# --------------------------------------------------------------------------- #
#
# test_every_script_imports above executes module scope only, and that is not
# where this project puts its imports of its own code. Three of the four
# breaks the bucket removal caused were inside functions:
#
#   preflight_checks.check_reward_equivalence   native_probability    (300732)
#   validate_prob_head  (late in main)          bucket_to_probability
#   check_warmstart_format.main                 BUCKET_SPEC
#
# A module-scope import test cannot see any of them, and reaching them needs a
# GPU, a vLLM engine or a 700 MB warm-start directory. So they are resolved
# STATICALLY: parse every file, find every `from prob_token.x import y` and
# `from data.x import y` at any depth, and check y against what the module
# actually exports. That is the point -- it covers the branches the suite
# cannot execute.


def _local_modules() -> dict:
    """Importable names per first-party module, by import."""
    import importlib
    import warnings

    warnings.filterwarnings("ignore")
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
    out = {}
    for pkg_dir, prefix in ((REPO / "src" / "prob_token", "prob_token"),
                            (REPO / "src" / "data", "data"),
                            (REPO / "src" / "evaluation", "evaluation")):
        for f in sorted(pkg_dir.glob("*.py")):
            if f.stem == "__init__":
                continue
            name = f"{prefix}.{f.stem}"
            try:
                out[name] = set(dir(importlib.import_module(name)))
            except BaseException:
                pass                     # reported by the module-scope test
    return out


def test_every_nested_import_of_our_own_code_resolves():
    import ast

    modules = _local_modules()
    assert modules, "no first-party modules could be imported"
    bad = []
    for path in sorted(
            [p for p in (REPO / "src").rglob("*.py")]
            + [p for p in (REPO / "scripts").rglob("*.py")]):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            exported = modules.get(node.module)
            if exported is None:
                continue                 # third-party, or a package __init__
            for alias in node.names:
                if alias.name == "*" or alias.name in exported:
                    continue
                bad.append(f"{path.relative_to(REPO)}:{node.lineno}  "
                           f"from {node.module} import {alias.name}")
    assert not bad, (
        f"{len(bad)} import(s) of our own code name something the module does "
        "not export. Inside a function, a cluster job finds this out after "
        "staging:\n  " + "\n  ".join(bad)
    )
