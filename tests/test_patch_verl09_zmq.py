"""Tests for scripts/patch_verl09_zmq.py."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("patch_verl09_zmq", ROOT / "scripts/patch_verl09_zmq.py")
pz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pz)


def test_patches_once_and_is_idempotent():
    once = pz.patch_text(f"import os\njob_id = {pz.OLD}\n")
    assert pz.NEW in once and pz.patch_text(once) == once


def test_refuses_when_upstream_moved():
    with pytest.raises(SystemExit):
        pz.patch_text("job_id = something_else()\n")


def test_main_patches_both_ends(tmp_path):
    d = tmp_path / "verl/workers/rollout/vllm_rollout"
    d.mkdir(parents=True)
    for name in pz.FILES:
        (d / name).write_text(f"x = {pz.OLD}\n")
    pz.main(str(tmp_path))
    pz.main(str(tmp_path))
    assert all((d / n).read_text().count("SLURM_JOB_ID") == 1 for n in pz.FILES)
