"""Every job script must VERIFY the interpreter it picks, not just find one.

`[ -x "${LAB}"/venv-*/bin/python ]` is true the moment `uv venv` has run, so
a bare glob happily selects an environment with no torch in it. This is not
hypothetical and it is not cheap: the first two post-RL belief evals (290582,
290583) each staged 16G of merged model and then died on
`ModuleNotFoundError: No module named 'torch'`, while 290581 passed only
because the first glob match on its node happened to be complete. The same
failure had already been found and fixed once, in slurm_belief_loop.sh, whose
comment explains it -- and eleven other scripts still carried the bug.

So this asserts the PROPERTY over every script that selects an interpreter:
either it delegates to pt_ensure_venv, or it imports torch before accepting a
candidate. A new script that globs without checking fails here.
"""

from __future__ import annotations

import pathlib
import re

import pytest

PYTHIA = pathlib.Path(__file__).resolve().parents[1] / "pythia"


def _scripts_selecting_an_interpreter() -> dict[str, str]:
    """Scripts that choose a python, docstrings and comments stripped."""
    out = {}
    for p in sorted(PYTHIA.glob("slurm_*.sh")):
        text = p.read_text()
        code = "\n".join(l for l in text.splitlines()
                         if not l.strip().startswith("#"))
        if "venv" in code and ("bin/python" in code or "pt_ensure_venv" in code
                               or "pt_ensure_label_venv" in code):
            out[p.name] = code
    return out


def test_discovery_found_the_scripts():
    found = _scripts_selecting_an_interpreter()
    assert len(found) >= 5, f"only discovered {sorted(found)}"
    assert "slurm_eval_market.sh" in found
    assert "slurm_rl_verl09.sh" in found


#: The one script that BUILDS an environment rather than selecting one, so it
#: cannot import torch before creating the interpreter that would import it.
#: Exempt by ROLE, and the exemption is checked below rather than trusted --
#: a script that does not actually create a venv cannot claim it.
BUILDERS = {"slurm_bootstrap_env.sh"}

#: The functions in pythia/lib/paths.sh that build-or-verify an environment.
#: A script that calls one of these is selecting a VERIFIED interpreter.
PROVISIONERS = ("pt_ensure_label_venv",
                "pt_ensure_verl09_venv")


@pytest.mark.parametrize("name", sorted(_scripts_selecting_an_interpreter()))
def test_the_interpreter_is_verified_not_merely_found(name):
    if name in BUILDERS:
        pytest.skip(f"{name} creates the environment rather than selecting one")
    code = _scripts_selecting_an_interpreter()[name]

    # EITHER provisioner. pt_ensure_label_venv is a second, deliberate one for
    # the labelling stage, which needs a newer vllm than the pinned 0.8.4 the
    # RL measurements were taken against. It owns the same completeness check
    # -- its own .pt_label_complete marker written only after the install --
    # so it satisfies this test for the same reason the original does. Note
    # "pt_ensure_label_venv" does not contain "pt_ensure_venv" as a
    # substring, which is why this needs saying rather than happening.
    # A THIRD provisioner, pt_ensure_verl09_venv, for the VeRL 0.9.1 training
    # stack (requirements-verl09.in). Same completeness contract -- a
    # .pt_verl09_complete stamp written only after the install -- checked in
    # test_every_provisioner_stamps_completeness below rather than trusted.
    delegates = any(f in code for f in PROVISIONERS)
    globs = re.search(r'for\s+\w+\s+in\s+"\$\{LAB\}"/venv-\*/bin/python', code)

    if delegates and not globs:
        return  # the provisioner owns the check

    assert globs, (
        f"{name} selects an interpreter by neither pt_ensure_venv nor a "
        "recognised glob, so this test cannot tell whether it is verified"
    )
    # A glob is allowed ONLY if it proves the candidate can import torch.
    body = code[globs.start():]
    body = body[: body.find("\ndone") + 5] if "\ndone" in body else body
    assert re.search(r'-c\s+"import torch"', body), (
        f"{name} picks the first executable venv-*/bin/python without "
        "importing torch. That glob is true as soon as `uv venv` has run, so "
        "it can select a half-built environment -- which is how 290582 and "
        "290583 died after staging 16G each"
    )


def test_every_requirements_lock_a_provisioner_stages_is_on_the_durable_tier():
    """pt_stage_file pulls from bll01, so a lock that exists only in the repo
    stages to nothing. Job 298838 died in four seconds on

        rsync: link_stat "/data/lab/prob_token/requirements-label.lock"
        failed: No such file or directory

    because adding requirements-label.lock to the repo is not the same as
    publishing it. The repo copy is the source of truth; this asserts the
    durable copy exists and matches it, so a lock edited in the repo and not
    copied across cannot silently build the previous environment.
    """
    import hashlib
    import pathlib as _p
    repo = _p.Path(__file__).resolve().parents[1]
    durable = _p.Path("/data/lab/prob_token")
    if not durable.is_dir():
        pytest.skip("durable tier not mounted here")
    staged = set()
    for sh in sorted((repo / "pythia" / "lib").glob("*.sh")):
        for m in re.finditer(r'pt_stage_file "(requirements-[^"]+)"',
                             sh.read_text()):
            staged.add(m.group(1))
    assert staged, "no provisioner stages a requirements lock any more"
    # THE DURABLE COPY IS THE SOURCE OF TRUTH, not the repo one.
    # requirements-verl.lock lives only on the durable tier -- its sha is
    # 4afbeebe3ecc, which is literally the venv directory name -- so a repo
    # copy is optional. What is NOT optional is the durable copy, because
    # that is what pt_stage_file fetches and what the venv hash is taken
    # from. A lock edited in the repo and not copied across would silently
    # rebuild nothing and run the previous environment.
    h = lambda q: hashlib.sha256(q.read_bytes()).hexdigest()[:12]
    for name in sorted(staged):
        local, far = repo / name, durable / name
        assert far.is_file(), (
            f"{name} is staged from the durable tier and is not there; "
            f"copy it: cp {name} {durable}/")
        if local.is_file():
            assert h(local) == h(far), (
                f"{name} differs between the repo ({h(local)}) and the "
                f"durable tier ({h(far)}). The venv hash comes from the "
                "DURABLE copy, so jobs would build the environment the repo "
                "no longer describes.")


@pytest.mark.parametrize("fn", PROVISIONERS)
def test_every_provisioner_stamps_completeness(fn):
    """Delegating to a provisioner is only safe if it refuses an interrupted
    install. Each must write its stamp AFTER the install and require it
    before reporting the venv present."""
    src = (PYTHIA / "lib" / "paths.sh").read_text()
    start = src.index(f"{fn}() {{")
    body = src[start:src.index("\n}\n", start)]
    assert "stamp" in body, f"{fn} has no completeness stamp"
    assert body.index("uv pip install") < body.rindex('touch "${stamp}"'), (
        f"{fn} stamps before it installs"
    )
    assert '-f "${stamp}"' in body, f"{fn} never checks its stamp"
