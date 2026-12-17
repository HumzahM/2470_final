"""fit_query.py end to end on a tiny surgered Qwen3: fit only the marker's
input row, then install it -- one row changes, nothing else does."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def surgered(tmp_path_factory):
    from test_surgery_end_to_end import _tiny
    tmp = tmp_path_factory.mktemp("q")
    base = _tiny("qwen3", tmp / "base")
    out = tmp / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_arm_checkpoints.py"),
                        "--base-model", str(base), "--out-dir", str(out),
                        "--arms", "prob_marker", "--skip-generation-check"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    return next(p for p in out.iterdir() if p.is_dir())


def _data(d: pathlib.Path):
    d.mkdir()
    for name, n in (("head_rows_truth.jsonl", 30), ("readout_heldout.jsonl", 6)):
        with open(d / name, "w") as f:
            for i in range(n):
                f.write(json.dumps({
                    "prompt": f"Event {i}: will it happen? Prior {0.3 + 0.01 * (i % 7):.2f}.",
                    "response": f"Reasoning step {i % 5}.\n\n<probability><|prob|></probability>",
                    "p_after": 0.2 + 0.6 * ((i * 7) % 10) / 10, "p_before": 0.5,
                    "cluster_id": f"c{i % 10}"}) + "\n")


def test_split_keeps_clusters_whole():
    from fit_query import split_val
    rows = [{"cluster": f"c{i % 7}"} for i in range(50)]
    tr, va = split_val(rows)
    assert {r["cluster"] for r in tr}.isdisjoint({r["cluster"] for r in va})
    assert tr and va


def test_the_gradient_reaches_only_the_marker_row(surgered):
    import fit_query as fq
    q = fq.Query(str(surgered), 1, device="cpu")
    ids = q.tok("hello world", add_special_tokens=False)["input_ids"]
    row = {"ids": ids + [q.mid], "m": len(ids)}
    q.state(row).sum().backward()
    assert q.delta.grad is not None and float(q.delta.grad.norm()) > 0
    assert all(p.grad is None for p in q.model.parameters()), "a backbone weight took a gradient"
    # a state BEFORE the marker cannot see the marker's row
    q.delta.grad = None
    q.model(input_ids=torch.tensor([row["ids"]]), use_cache=False)
    q.captured[0, row["m"] - 1].float().sum().backward()
    assert q.delta.grad is None or float(q.delta.grad.norm()) == 0


def test_fit_runs_and_keeps_the_best_val_point(surgered, tmp_path):
    import fit_query as fq
    _data(tmp_path / "data")
    qf = tmp_path / "q.pt"
    rc = fq.main(["fit", "--model-dir", str(surgered), "--data", str(tmp_path / "data"),
                  "--layer", "1", "--out", str(qf), "--device", "cpu", "--rounds", "2",
                  "--steps", "2", "--accum", "4", "--lr-query", "1e-2"])
    assert rc == 0
    blob = torch.load(qf, weights_only=False)
    m = blob["metrics"]
    assert m["n_train"] + m["n_val"] == 30 and m["n_test"] == 6
    assert m["val_query"] <= m["val_init"] + 1e-9
    assert (m["best_round"] == 0) == (float(blob["delta"].norm()) == 0)


def test_apply_changes_only_the_marker_row(surgered, tmp_path):
    import shutil

    import fit_query as fq
    from safetensors.torch import load_file
    d = tmp_path / "m"
    shutil.copytree(surgered, d)
    before = load_file(str(d / "model.safetensors"))
    key = next(k for k in before if k.endswith("embed_tokens.weight"))
    from transformers import AutoTokenizer

    from prob_token.infer_readout import marker_id
    mid = marker_id(AutoTokenizer.from_pretrained(d))
    e0 = before[key][mid].float()
    delta = torch.randn_like(e0) * 0.1
    qf = tmp_path / "q.pt"
    torch.save({"row": e0 + delta, "e0": e0, "delta": delta, "marker_id": mid}, qf)
    assert fq.main(["apply", "--model-dir", str(d), "--query", str(qf)]) == 0
    after = load_file(str(d / "model.safetensors"))
    assert torch.equal(after[key][mid], (e0 + delta).to(after[key].dtype))
    keep = torch.ones(after[key].shape[0], dtype=torch.bool)
    keep[mid] = False
    assert torch.equal(after[key][keep], before[key][keep])
    assert all(torch.equal(after[k], before[k]) for k in before if k != key)
    # idempotent, and a row that is neither init nor fitted is refused
    assert fq.main(["apply", "--model-dir", str(d), "--query", str(qf)]) == 0
    torch.save({"row": e0 + 2 * delta, "e0": e0 + 5, "delta": delta, "marker_id": mid}, qf)
    with pytest.raises(SystemExit):
        fq.main(["apply", "--model-dir", str(d), "--query", str(qf)])
