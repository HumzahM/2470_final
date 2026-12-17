"""The SFT job's head half, on CPU: shard parts -> merged caches -> fits -> readout.

The 1-GPU head-variant job read every chain three times and needed the
backbone pushed to bll01. Now slurm_sft_verl09.sh extracts once, sharded
over the job's GPUs (marker_features.py), and everything after is a cache
read. These tests pin the contracts that make that equivalent:
  * a merged cache carries the key fit_prob_head.py computes, so it is
    REUSED (a mismatch would silently re-extract -- on a node with no GPU
    budget left, or fail outright with the model deleted);
  * --targets-from pairs each cached feature with the SAME chain's target;
  * readout_check.py --features-cache reads the right rows.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

H = 6


def _rows(n, truth=False):
    out = []
    for i in range(n):
        own = 0.1 + 0.8 * i / (n - 1)
        pa = 0.9 if i % 2 else 0.2
        t = pa if truth else own
        out.append({"prompt": f"q{i}", "response": f"r{i}", "event_id": f"e{i // 2}",
                    "cluster_id": f"c{i // 2}", "own": own, "p_after": pa, "p_before": 0.5,
                    "target_bucket": int(round(t * 1000)),
                    "original_probability": t})
    return out


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _setup(tmp_path, n=40, nshards=3):
    import marker_features

    m = tmp_path / "model"
    m.mkdir()
    (m / "model.safetensors").write_bytes(b"w")
    own, truth, held = tmp_path / "own.jsonl", tmp_path / "truth.jsonl", tmp_path / "held.jsonl"
    _write(own, _rows(n))
    _write(truth, _rows(n, truth=True))
    _write(held, _rows(10))
    g = torch.Generator().manual_seed(0)
    w = torch.randn(H, generator=g)
    prefix = str(tmp_path / "part")
    for rows_path, nrows in ((own, n), (held, 10)):
        rows = [json.loads(l) for l in open(rows_path)]
        for s in range(nshards):
            idx = list(range(s, nrows, nshards))
            # feature = noise + a direction that encodes own; row 5 "had no marker"
            idx = [i for i in idx if i != 5]
            feats = torch.stack([torch.randn(H, generator=g) * 0.01 +
                                 w * (rows[i]["own"] - 0.5) for i in idx]) if idx else torch.zeros(0, H)
            torch.save({"feats": feats, "kept": idx, "groups": [rows[i]["cluster_id"] for i in idx],
                        "skipped": int(5 in range(s, nrows, nshards))},
                       marker_features._part(prefix, str(rows_path), s))
    caches = [tmp_path / "own.pt", tmp_path / "held.pt"]
    assert marker_features.main(["merge", "--model-dir", str(m), "--nshards", str(nshards),
                                 "--max-len", "128", "--rows", str(own), str(held),
                                 "--out-prefix", prefix, "--caches", *map(str, caches)]) == 0
    return m, own, truth, held, caches


def test_merge_restores_row_order_and_matches_fit_key(tmp_path):
    import fit_prob_head
    import marker_features

    m, own, _t, _h, caches = _setup(tmp_path)
    blob = torch.load(caches[0], weights_only=True)
    assert blob["kept"] == [i for i in range(40) if i != 5]
    assert blob["skipped"] == 1
    assert blob["key"] == fit_prob_head.features_key(marker_features.fit_args(128), m, own)
    rows = [json.loads(l) for l in open(own)]
    assert blob["targets"].tolist() == [rows[k]["target_bucket"] for k in blob["kept"]]


def test_retarget_pairs_each_feature_with_its_own_chain(tmp_path):
    import fit_prob_head

    rows, truth = _rows(8), _rows(8, truth=True)
    got = fit_prob_head.retarget(rows, truth, [0, 3, 7])
    assert got.tolist() == [truth[i]["target_bucket"] for i in (0, 3, 7)]
    truth[3]["response"] = "another chain"
    import pytest
    with pytest.raises(SystemExit):
        fit_prob_head.retarget(rows, truth, [0, 3, 7])


def test_fits_and_readout_run_from_caches_alone(tmp_path):
    m, own, truth, held, caches = _setup(tmp_path)
    py = sys.executable
    env = {"PYTHONPATH": f"{REPO / 'src'}:{REPO / 'scripts'}", "CUDA_VISIBLE_DEVICES": "",
           "PATH": "/usr/bin:/bin"}
    for out, extra in (("prob_head_all8own.pt", []),
                       ("prob_head_all8truth.pt", ["--targets-from", str(truth)])):
        r = subprocess.run([py, str(REPO / "scripts/fit_prob_head.py"), "--model-dir", str(m),
                            "--examples", str(own), "--features-cache", str(caches[0]),
                            "--out", str(m / out), "--chat-format", "--solver", "ridge",
                            "--max-len", "128", "--gate", "warn", *extra],
                           capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert "reused cached features" in r.stdout, "the cache was not reused"
    rj = tmp_path / "readout.json"
    r = subprocess.run([py, str(REPO / "scripts/readout_check.py"), "--model-dir", str(m),
                        "--rows", str(held), "--features-cache", str(caches[1]),
                        "--heads", "prob_head_all8own.pt", "prob_head_all8truth.pt",
                        "--out", str(rj)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads(rj.read_text())
    assert res["prob_head_all8own.pt"]["n"] == 9
    # the own-number head tracks the chain's number; the truth head need not
    assert res["prob_head_all8own.pt"]["corr_vs_own"] > 0.8   # misaligned rows give ~0
    assert res["prob_head_all8own.pt"]["rms_vs_own"] < res["prob_head_all8truth.pt"]["rms_vs_own"]
