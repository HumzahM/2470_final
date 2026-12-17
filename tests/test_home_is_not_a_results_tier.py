"""$HOME is 14G on this cluster, and a job that writes results there fails
AFTER the GPU work rather than before it.

Job 298864: a two-GPU allocation, nine minutes to load a 48 GiB checkpoint,
all 16,034 pairs judged correctly in 5m16s at 50.6 prompts/s -- and then

  OSError: [Errno 28] No space left on device:
    'data/news_match/relevance_val_gemma-4-26B-A4B-it.jsonl'

on the single line that opened the output file. Every verdict was in memory
and none of them reached disk. $HOME was at 100%, 0 bytes free, and what had
filled it was not the project at all: 1.6G of bootstrapped Rust toolchain
under ~/.cache/puccinialin, 1.1G of uv download cache, 262M of vLLM
torch.compile cache.

Two separate invariants come out of that, and both are tested here:

  1. results go under ${LAB} and reach the durable tier with pt_push,
     because ${LAB} is node-local scratch with room and $HOME is not a
     results tier;
  2. caches that a tool will happily regenerate must not default into
     $HOME, because they are what fills it.
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
PATHS_SH = REPO / "pythia" / "lib" / "paths.sh"
SLURM = sorted((REPO / "pythia").glob("slurm_*.sh"))


def bash(snippet: str):
    return subprocess.run(["bash", "-c", snippet], capture_output=True,
                          text=True)


# --- the guard ---------------------------------------------------------

def test_pt_require_space_passes_when_there_is_room(tmp_path):
    r = bash(f'. "{PATHS_SH}"; pt_require_space "{tmp_path}" 1; echo rc=$?')
    assert "rc=0" in r.stdout, r.stdout + r.stderr
    assert "free space" in r.stdout


def test_pt_require_space_fails_when_there_is_not(tmp_path):
    """An exabyte is more than any filesystem here has."""
    r = bash(f'. "{PATHS_SH}"; '
             f'pt_require_space "{tmp_path}" 1000000000; echo rc=$?')
    assert "rc=1" in r.stdout, r.stdout + r.stderr
    assert "FATAL" in r.stderr


def test_the_failure_message_names_the_fix_not_just_the_symptom(tmp_path):
    """"No space left on device" is the symptom. The fix is that results do
    not belong in $HOME, and a message that does not say so sends the reader
    looking for something to delete."""
    r = bash(f'. "{PATHS_SH}"; pt_require_space "{tmp_path}" 1000000000')
    for phrase in ("298864", "${LAB}", "pt_push", "14G"):
        assert phrase in r.stderr, phrase


def test_pt_require_space_needs_a_directory():
    """Called bare it must abort loudly. util_start had the same contract and
    being called bare under `set -u` took a whole job down with its child
    (298794), so this one is checked rather than assumed."""
    r = bash(f'. "{PATHS_SH}"; pt_require_space; echo rc=$?')
    assert "rc=0" not in r.stdout


def test_an_unreadable_path_does_not_block_the_job(tmp_path):
    """The guard exists to save allocations, not to become a new way to lose
    them. If df says nothing, it warns and lets the job run."""
    r = bash(f'. "{PATHS_SH}"; '
             f'pt_require_space "/nonexistent/cannot/mkdir" 1; echo rc=$?')
    assert "rc=0" in r.stdout, r.stdout + r.stderr


# --- where results go --------------------------------------------------

#: `OUT=`, `--out`, `OUTDIR=` pointing at a path under data/ or $HOME
HOME_WRITE = re.compile(
    r'(?:^|\s)(?:OUT|OUTDIR|OUT_DIR)="\$\{(?:OUT|OUTDIR|OUT_DIR)'
    r':-(?:data/|\$\{HOME\}|~/)')


@pytest.mark.parametrize("path", SLURM, ids=lambda p: p.name)
def test_no_job_defaults_its_output_into_home(path):
    text = path.read_text()
    bad = [l.strip() for l in text.splitlines() if HOME_WRITE.search(l)]
    assert not bad, (
        f"{path.name} defaults its output under $HOME:\n  "
        + "\n  ".join(bad)
        + "\n$HOME is 14G here. Results go under ${LAB} and reach the "
          "durable tier with pt_push (job 298864)."
    )


# --- caches ------------------------------------------------------------

@pytest.mark.parametrize("path", SLURM, ids=lambda p: p.name)
def test_hf_home_is_never_left_at_its_default(path):
    """transformers caches tens of GB and the default is ~/.cache/huggingface.

    Only checked for jobs that actually download a model: a job with no
    --gres has no engine to feed.
    """
    text = path.read_text()
    if "--gres" not in text:
        pytest.skip("no GPU, no model download")
    pulls_model = any(k in text for k in ("vllm", "vLLM", "from_pretrained",
                                          "HF_HUB", "huggingface"))
    if not pulls_model:
        pytest.skip("does not reach the hub")
    assert "HF_HOME" in text, (
        f"{path.name} may download to ~/.cache/huggingface on a 14G $HOME"
    )


#: A result path handed to a script as an argument, pointing into $HOME.
#: The `OUT=` form above misses these: slurm_eval_belief.sh wrote its
#: per-row file to "${REPO}/belief_rows_...", and ${REPO} is $HOME/prob-token.
ARG_HOME_WRITE = re.compile(
    r'--(?:out|per-row|per_row|output|log|save)[= ]"\$\{(?:REPO|HOME)\}/')


@pytest.mark.parametrize("path", SLURM, ids=lambda p: p.name)
def test_no_job_passes_a_home_path_as_an_output_argument(path):
    text = path.read_text()
    bad = [l.strip() for l in text.splitlines() if ARG_HOME_WRITE.search(l)]
    assert not bad, (
        f"{path.name} writes a result into $HOME:\n  " + "\n  ".join(bad)
        + "\n${REPO} is $HOME/prob-token and $HOME is 14G (job 298864)."
    )


def test_the_market_eval_archives_its_results():
    """Per-row predictions are the only route to a paired CI, so losing them
    to the /hpc_temp purge means running both arms again. The belief eval
    carried this invariant until the synthetic task was retired."""
    text = (REPO / "pythia" / "slurm_eval_market.sh").read_text()
    assert "pt_push" in text
    assert "pt_on_exit" in text


# --- the build toolchain ----------------------------------------------
#
# vllm 0.33 depends on llguidance, which has no wheel here and builds through
# maturin, which bootstraps a Rust toolchain with puccinialin. puccinialin
# caches under XDG_CACHE_HOME -- ~/.cache/puccinialin -- which is 1.6 GB on a
# 14G $HOME and, worse, is SHARED NFS while the venv lock is node-local.
# Jobs 298904 and 298905 both died in seconds on
#
#   CalledProcessError: '[.../cargo, --version]' returned exit 1
#
# reading a toolchain another node was mid-way through writing.


def test_the_label_venv_builds_its_rust_toolchain_node_local():
    text = PATHS_SH.read_text()
    body = text[text.index("pt_ensure_label_venv()"):
                text.index("pt_ensure_verl09_venv()")]
    for var in ("XDG_CACHE_HOME", "CARGO_HOME", "RUSTUP_HOME"):
        assert f'export {var}="${{' in body, var
        assert "${LAB}" in body
    # And set BEFORE the install that triggers the bootstrap.
    assert body.index("XDG_CACHE_HOME") < body.index("uv pip install")


def test_the_node_local_rust_cache_is_cleaned_up():
    """It is a GB-scale build artefact on shared scratch, not a cache worth
    keeping: the venv it produced is the artefact."""
    text = PATHS_SH.read_text()
    body = text[text.index("pt_ensure_label_venv()"):
                text.index("pt_ensure_verl09_venv()")]
    assert 'rm -rf "${UV_CACHE_DIR}" "${XDG_CACHE_HOME}"' in body


def test_the_rust_cache_is_unique_per_job():
    """Two jobs on the SAME node are serialised by flock 9, but the path
    must still not be a fixed one that a killed build leaves half-written."""
    text = PATHS_SH.read_text()
    body = text[text.index("pt_ensure_label_venv()"):
                text.index("pt_ensure_verl09_venv()")]
    assert "xdg-label-${SLURM_JOB_ID:-local}" in body
