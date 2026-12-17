"""A knob the launcher declares and never passes is worse than no knob.

Every setting in slurm_eval_market.sh that the caller can set has to reach
`eval_market_update.py`, because the failure mode is silent: the job reports
the value it was given in its header, runs the eval at the DEFAULT, and the
numbers look like the condition that was asked for. MAX_NEW_TOKENS is the one
that would hurt most -- a completion that saturates the cap never reaches its
<probability> span, so the row is an unparsed loss rather than a truncated
answer, and job 321778 lost one row of eight to exactly that on Qwen3.8-27B.
"""

from __future__ import annotations

import pathlib
import re

import pytest

LAUNCHER = (pathlib.Path(__file__).resolve().parents[1]
            / "pythia" / "slurm_eval_market.sh")
EVAL = (pathlib.Path(__file__).resolve().parents[1]
        / "scripts" / "eval_market_update.py")


def code() -> str:
    """The launcher with comment lines stripped."""
    return "\n".join(l for l in LAUNCHER.read_text().splitlines()
                     if not l.strip().startswith("#"))


#: env var -> the CLI flag it must arrive as.
KNOBS = {
    "MAX_NEW_TOKENS": "--max-new-tokens",
    "MAX_MODEL_LEN": "--max-model-len",
    "GPU_FRAC": "--gpu-frac",
    "MAX_NEWS": "--max-news",
    "BODY_CHARS": "--body-chars",
    "SAMPLES": "--samples",
    "TEMPERATURE": "--temperature",
}


@pytest.mark.parametrize("var,flag", sorted(KNOBS.items()))
def test_a_declared_knob_reaches_the_eval(var, flag):
    c = code()
    assert re.search(rf'{var}="\$\{{{var}:-', c), (
        f"{var} is not declared with a default in the launcher"
    )
    assert re.search(rf'{flag} "\$\{{{var}\}}"', c), (
        f"{var} is declared but never passed as {flag}; the job would print "
        f"the requested value and run the eval at its own default"
    )


@pytest.mark.parametrize("flag", sorted(set(KNOBS.values())))
def test_the_flag_exists_on_the_eval(flag):
    """A pass-through to a flag argparse does not know dies in argparse --
    after the model has staged, which is 16-62 GB of transfer for a typo."""
    assert f'"{flag}"' in EVAL.read_text(), f"{flag} is not a CLI flag"


def test_the_eval_runs_on_the_label_venv_and_says_so_in_the_name():
    """Every gold eval in results/ ran under the label venv (vLLM 0.33) and its
    run name ends "-label"; gold_table.py finds the evals by that name."""
    c = code()
    assert "pt_ensure_label_venv" in c and "pt_ensure_venv " not in c
    assert 'TAG="${TAG}-label"' in c


def test_the_rl_launcher_always_saves():
    """VeRL 0.9.1 saves only when save_freq > 0, so -1 means NEVER (canary
    324719: 39 steps, no model). The launcher must pass a positive value and
    refuse anything else."""
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "pythia" / "slurm_rl_verl09.sh").read_text()
    assert 'trainer.save_freq="${SAVE_FREQ}"' in src
    assert "trainer.save_freq=-1" not in src
    assert 'SAVE_FREQ="${SAVE_FREQ:-20}"' in src
    assert "SAVE_FREQ must be a positive integer" in src
