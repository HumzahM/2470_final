"""slurm_base_chain.sh DESIGN switch, run for real against stub stages.

Each stub records the environment it was called with, so the test sees what
the chain actually hands each stage -- not what the script text looks like.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
STAGES = ("slurm_sft_verl09.sh", "slurm_eval_market.sh", "slurm_head_probe_study.sh", "slurm_rl_verl09.sh")
KEYS = ("QUERY_FILE", "EXPORT_POOL", "QUERY_FIT", "PROB_HEAD_FILE", "PT_PATHWISE_COEF", "ARM", "VARIANT", "SFT_VARIANT", "MARKER_ONLY", "RL_FROM_BASE", "MODEL_REL", "HEAD_LAYER")


def run_chain(tmp_path, **env):
    repo = tmp_path / "repo"
    (repo / "pythia" / "lib").mkdir(parents=True)
    shutil.copy(ROOT / "pythia" / "slurm_base_chain.sh", repo / "pythia")
    log = tmp_path / "calls.log"
    (repo / "pythia" / "lib" / "paths.sh").write_text(
        'LAB="%s"\npt_on_exit() { trap "$1" EXIT; }\n'
        'pt_stage() { mkdir -p "$LAB/$1" && echo "{}" > "$LAB/$1/config.json"; }\n' % (tmp_path / "lab"))
    for s in STAGES:
        lines = " ".join(f'{k}=${{{k}:-}}' for k in KEYS)
        (repo / "pythia" / s).write_text(f'echo "{s} {lines}" >> "{log}"\n')
    full = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME")}
    full.update(PT_REPO=str(repo), FOLD="0", BASE="Qwen3-8B", **env)
    r = subprocess.run(["bash", str(repo / "pythia" / "slurm_base_chain.sh")],
                       env=full, capture_output=True, text=True)
    calls = log.read_text().splitlines() if log.exists() else []
    return r, calls


def call(calls, stage):
    found = [c for c in calls if c.startswith(stage)]
    assert len(found) == 1, (stage, calls)
    return dict(kv.split("=", 1) for kv in found[0].split()[1:])


def test_minimal_text_arm_skips_sft_and_rls_from_the_base_model(tmp_path):
    r, calls = run_chain(tmp_path, ARM="baseline", RL="1", DESIGN="minimal")
    assert r.returncode == 0, r.stderr
    assert [c.split()[0] for c in calls] == ["slurm_rl_verl09.sh"]
    rl = call(calls, "slurm_rl_verl09.sh")
    assert rl["RL_FROM_BASE"] == "1" and rl["SFT_VARIANT"] == "-nosft"


def test_minimal_marker_arm_rls_from_the_untrained_surgery_model(tmp_path):
    r, calls = run_chain(tmp_path, ARM="prob_marker", HEAD_LAYER="32", RL="1", DESIGN="minimal")
    assert r.returncode == 0, r.stderr
    assert [c.split()[0] for c in calls] == ["slurm_head_probe_study.sh", "slurm_rl_verl09.sh"]
    assert call(calls, "slurm_head_probe_study.sh")["SFT_VARIANT"] == "-nosft"
    rl = call(calls, "slurm_rl_verl09.sh")
    assert rl["SFT_VARIANT"] == "-nosft" and rl["RL_FROM_BASE"] == ""
    assert "no SFT: models/verl09/sft/Qwen3-8B-prob_marker-fold0-nosft <- models/verl09/Qwen3-8B-prob_marker" in r.stdout


@pytest.mark.parametrize("arm,extra", [("baseline", {}), ("prob_marker", {"HEAD_LAYER": "32"})])
def test_full_design_is_unchanged(tmp_path, arm, extra):
    r, calls = run_chain(tmp_path, ARM=arm, RL="1", **extra)
    assert r.returncode == 0, r.stderr
    sft = call(calls, "slurm_sft_verl09.sh")
    assert sft["MARKER_ONLY"] == "" and sft["VARIANT"] == ""
    rl = call(calls, "slurm_rl_verl09.sh")
    assert rl["SFT_VARIANT"] == "" and rl["RL_FROM_BASE"] in ("", "0")


@pytest.mark.parametrize("arm", ["baseline", "prob_marker"])
def test_minimal_without_rl_is_refused(tmp_path, arm):
    r, calls = run_chain(tmp_path, ARM=arm, HEAD_LAYER="32", RL="0", DESIGN="minimal")
    assert r.returncode != 0 and not calls


def test_pathwise_coef_defaults_to_10(tmp_path):
    r, calls = run_chain(tmp_path, ARM="prob_marker", HEAD_LAYER="32", RL="1", DESIGN="minimal")
    assert r.returncode == 0, r.stderr
    assert call(calls, "slurm_rl_verl09.sh")["PT_PATHWISE_COEF"] == "10"


def test_grpo_only_marker_arm_has_its_own_model_dir(tmp_path):
    r, calls = run_chain(tmp_path, ARM="prob_marker", HEAD_LAYER="32", RL="1", DESIGN="minimal", PW_COEF="0")
    assert r.returncode == 0, r.stderr
    rl = call(calls, "slurm_rl_verl09.sh")
    assert rl["PT_PATHWISE_COEF"] == "0" and rl["SFT_VARIANT"] == "-nosft-pw0"
    assert call(calls, "slurm_head_probe_study.sh")["SFT_VARIANT"] == "-nosft-pw0"


@pytest.mark.parametrize("env", [{"ARM": "baseline", "RL": "1", "DESIGN": "minimal"},
                                 {"ARM": "prob_marker", "HEAD_LAYER": "32", "RL": "0"}])
def test_pw_coef_refused_where_it_does_nothing(tmp_path, env):
    r, calls = run_chain(tmp_path, PW_COEF="0", **env)
    assert r.returncode != 0 and not calls


def test_query_marker_arm_reads_at_the_marker_with_a_fitted_query(tmp_path):
    r, calls = run_chain(tmp_path, ARM="prob_marker", HEAD_LAYER="32", RL="1", DESIGN="minimal",
                         READ_AT="marker", QUERY_FIT="1")
    assert r.returncode == 0, r.stderr
    probe = call(calls, "slurm_head_probe_study.sh")
    assert probe["EXPORT_POOL"] == "on" and probe["QUERY_FIT"] == "1" and probe["SFT_VARIANT"] == "-nosft-q"
    rl = call(calls, "slurm_rl_verl09.sh")
    assert rl["PROB_HEAD_FILE"] == "prob_head_L32on.pt" and rl["SFT_VARIANT"] == "-nosft-q"


def test_read_at_marker_without_query_fit_keeps_the_nosft_dir(tmp_path):
    r, calls = run_chain(tmp_path, ARM="prob_marker", HEAD_LAYER="32", RL="1", DESIGN="minimal",
                         READ_AT="marker", PW_COEF="0")
    assert r.returncode == 0, r.stderr
    rl = call(calls, "slurm_rl_verl09.sh")
    assert rl["PROB_HEAD_FILE"] == "prob_head_L32on.pt" and rl["SFT_VARIANT"] == "-nosft-pw0"
    assert call(calls, "slurm_head_probe_study.sh")["QUERY_FIT"] == "0"


@pytest.mark.parametrize("env", [
    {"ARM": "baseline", "RL": "1", "DESIGN": "minimal", "READ_AT": "marker"},
    {"ARM": "prob_marker", "HEAD_LAYER": "32", "RL": "1", "READ_AT": "marker"},          # full design
    {"ARM": "prob_marker", "HEAD_LAYER": "32", "RL": "1", "DESIGN": "minimal", "QUERY_FIT": "1"},
])
def test_read_at_and_query_fit_refused_where_they_do_not_apply(tmp_path, env):
    r, calls = run_chain(tmp_path, **env)
    assert r.returncode != 0 and not calls


def test_query_job_installs_a_fitted_query(tmp_path):
    r, calls = run_chain(tmp_path, ARM="prob_marker", HEAD_LAYER="32", RL="1", DESIGN="minimal",
                         READ_AT="marker", QUERY_FIT="1", QUERY_JOB="361267")
    assert r.returncode == 0, r.stderr
    assert call(calls, "slurm_head_probe_study.sh")["QUERY_FILE"] == \
        "runs/headprobe/Qwen3-8B-fold0-nosft-q/361267/query.pt"


def test_query_job_without_query_fit_is_refused(tmp_path):
    r, calls = run_chain(tmp_path, ARM="prob_marker", HEAD_LAYER="32", RL="1", DESIGN="minimal",
                         READ_AT="marker", QUERY_JOB="361267")
    assert r.returncode != 0 and not calls
