#!/usr/bin/env python3
"""Make VeRL 0.9's weight-sync socket unique per Slurm job.

VeRL names the colocated weight-transfer socket
``/tmp/rl-colocate-zmq-{ray_job_id}-replica-R-rank-K.sock``. Every Slurm job
starts its own Ray cluster, so ``ray_job_id`` is ``01000000`` in all of them,
and two RL jobs sharing a node (two 4-GPU jobs on one 8-GPU host) bind the
same paths. One job then receives the other's bucket metadata: vLLM raised
``TypeError: 'str' object is not callable`` in ``rebuild_ipc`` or ``CUDA error:
invalid argument`` in ``_new_shared_cuda``, and the trainer hung in NCCL for 30
minutes (350983, 350985, 350989, all on pgpu022, all failing together).

Both ends of the socket call ``ray.get_runtime_context().get_job_id()``: the
trainer in ``vllm_rollout.py`` and, through ``VERL_RAY_JOB_ID``, the vLLM
worker set up in ``vllm_async_server.py``. Prefixing both with
``SLURM_JOB_ID`` keeps them equal to each other and distinct across jobs.
Idempotent; the venv is node-local and shared, so this runs at every job start.
"""
from __future__ import annotations

import sys
from pathlib import Path

OLD = "ray.get_runtime_context().get_job_id()"
NEW = 'os.environ.get("SLURM_JOB_ID", "") + ray.get_runtime_context().get_job_id()'
FILES = ("vllm_rollout.py", "vllm_async_server.py")


def patch_text(text: str) -> str:
    if NEW in text:
        return text
    if text.count(OLD) != 1:
        raise SystemExit(f"expected one {OLD!r}, found {text.count(OLD)}: VeRL changed, re-check the socket naming")
    return text.replace(OLD, NEW)


def main(site_packages: str) -> None:
    d = Path(site_packages) / "verl/workers/rollout/vllm_rollout"
    for name in FILES:
        p = d / name
        text = p.read_text()
        new = patch_text(text)
        if new != text:
            tmp = p.with_suffix(".py.pt-tmp")
            tmp.write_text(new)
            tmp.replace(p)  # atomic: a concurrent job never imports a half-written file
            print(f"patched {p}")
        else:
            print(f"already patched {p}")


if __name__ == "__main__":
    main(sys.argv[1])
