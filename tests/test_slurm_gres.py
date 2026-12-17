"""Every GPU job must REQUEST the GPUs it uses.

Found the hard way. ``slurm_warmstart.sh`` and ``slurm_continued_rl.sh`` had no
``#SBATCH --gres`` line at all and derived their device count from
``nvidia-smi --list-gpus``, which counts the NODE's cards rather than the job's.
That is wrong in both directions:

- **too few**: job 255074 was allocated none, saw none, staged 31 GB, and then
  died inside torch with "No available nccl backend found on device type cpu";
- **too many, which is worse**: it can see cards allocated to ANOTHER job and
  run on them. The earlier free-form warm starts printed "gpus 8" from a
  request for zero, so they may have been doing precisely that, and no
  throughput number from them can be trusted.

Neither case is a crash you would notice in the right place, and the second is
not a crash at all.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PYTHIA = Path(__file__).resolve().parent.parent / "pythia"

#: Scripts that deliberately hold no GPU. Each must say so in a comment, so
#: "no --gres" is a recorded decision rather than an omission.
#:
#: slurm_check_verl_arch.sh mentions vllm because it ASKS THE REGISTRY a
#: question -- is this architecture known to the stack VeRL rolls out with --
#: and never puts a tensor on a card. The whole point of it is to answer that
#: before a GPU job is submitted, so holding one would defeat it.
CPU_ONLY = {"slurm_prestage.sh", "slurm_check_verl_arch.sh", "slurm_dequant_mxfp4.sh"}

#: Signals that a script actually puts work on a GPU.
GPU_MARKERS = (
    "nvidia-smi",
    "n_gpus_per_node",
    "nproc_per_node",
    "tensor_parallel_size",
    "tensor-parallel-size",
    "gpu_memory_utilization",
    "pt_gpu_count",
    "vllm",
)


def _scripts():
    return sorted(PYTHIA.glob("slurm_*.sh"))


def test_there_are_scripts_to_check():
    assert _scripts(), "no SLURM scripts found; the glob is wrong"


@pytest.mark.parametrize("path", _scripts(), ids=lambda p: p.name)
def test_gpu_scripts_request_gpus(path: Path):
    text = path.read_text()
    uses_gpu = any(m in text for m in GPU_MARKERS)
    has_gres = re.search(r"^#SBATCH\s+--gres=gpu", text, re.MULTILINE) is not None

    if path.name in CPU_ONLY:
        assert not has_gres, f"{path.name} is listed CPU-only but requests a GPU"
        assert "--gres" in text, (
            f"{path.name} holds no GPU; say so in a comment so the absence is "
            "a decision and not an omission"
        )
        return

    if uses_gpu:
        assert has_gres, (
            f"{path.name} puts work on a GPU but has no '#SBATCH --gres=gpu' "
            "line. SLURM will allocate none, and the script will either die "
            "in torch after staging or silently use another job's cards."
        )


@pytest.mark.parametrize("path", _scripts(), ids=lambda p: p.name)
def test_device_count_comes_from_the_allocation(path: Path):
    """Not from nvidia-smi, which counts the node rather than the job."""
    text = path.read_text()
    offenders = [
        line.strip()
        for line in text.splitlines()
        if "nvidia-smi" in line
        and "--list-gpus" in line
        and not line.strip().startswith("#")
    ]
    assert not offenders, (
        f"{path.name} counts devices with nvidia-smi: {offenders}. Use "
        "pt_gpu_count (SLURM_GPUS_ON_NODE), which reports the ALLOCATION."
    )


# ── a smoke run may use whatever is free; a real run may not ───────────────
#
# The 8-GPU requirement protects the experiment: the batch size is matched
# across arms, so a different rank count changes what is being measured, not
# just how fast. But it also made a plumbing check impossible to run while the
# cluster had no 8-GPU block free for hours -- 131 of 136 GPUs allocated, the
# largest gap 3 cards -- which is exactly when a plumbing check is most
# useful. SMOKE=1 is therefore exempt, and says so in its own log.

RL = _pathlib.Path(__file__).resolve().parents[1] / "pythia" / "slurm_continued_rl.sh" \
    if "_pathlib" in dir() else None


def _rl_text():
    import pathlib

    return (pathlib.Path(__file__).resolve().parents[1]
            / "pythia" / "slurm_continued_rl.sh").read_text()


# ── one bad node must not eat the whole queue ──────────────────────────────
#
# Jobs 258780, 258811, 258812, 258813 and 258814 were five different ablations
# and all five died on pgpu008, each in three to five minutes, each releasing
# the node to the next one in our own queue. The error was OSError 28 from a
# multiprocessing SemLock -- /dev/shm, not disk, despite the wording -- raised
# 2000 lines into a Ray traceback while HuggingFace datasets filtered prompts.


