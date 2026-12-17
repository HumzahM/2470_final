"""cast_bf16.py halves the SFT push without changing what consumers load."""

from __future__ import annotations

import json
import pathlib
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def test_cast_is_what_a_bf16_load_would_see(tmp_path):
    from safetensors.torch import load_file, save_file

    import cast_bf16

    w = {"a": torch.randn(4, 4), "ids": torch.arange(3), "b": torch.randn(2).bfloat16()}
    save_file(w, str(tmp_path / "model-00001.safetensors"), metadata={"format": "pt"})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": 1}, "weight_map": {k: "model-00001.safetensors" for k in w}}))
    (tmp_path / "config.json").write_text(json.dumps(
        {"torch_dtype": "float32", "text_config": {"dtype": "float32"}}))
    cast_bf16.cast_dir(tmp_path)
    out = load_file(str(tmp_path / "model-00001.safetensors"))
    assert out["a"].dtype == torch.bfloat16
    assert torch.equal(out["a"], w["a"].to(torch.bfloat16))
    assert torch.equal(out["ids"], w["ids"]) and torch.equal(out["b"], w["b"])
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["torch_dtype"] == "bfloat16" and cfg["text_config"]["dtype"] == "bfloat16"
    idx = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert idx["metadata"]["total_size"] == 16 * 2 + 3 * 8 + 2 * 2
    assert not list(tmp_path.glob("*.tmp"))
    # idempotent: a rerun after an interrupted cast is safe
    cast_bf16.cast_dir(tmp_path)
    assert torch.equal(load_file(str(tmp_path / "model-00001.safetensors"))["a"], out["a"])
