#!/usr/bin/env python3
"""Cast an HF model directory's fp32 safetensors to bf16, in place.

VeRL's SFT ``hf_model`` save writes the FSDP fp32 master weights: gemma-4-26B
came out at 103 GB, twice its bf16 size. Every consumer reads bf16 anyway --
the vLLM eval and rollout, fit_prob_head.py and readout_check.py all load
``dtype=bfloat16`` -- so the fp32 copy only doubles the push to bll01, and
that push ran with all 8 GPUs of the SFT allocation idle (329708: ~6 min per
run at 300 MB/s, 73 min when the link was shared; 329734: 47+ min for 27B).

Shard by shard, each written to a temp file and renamed, so an interrupted
cast leaves every shard either fp32 or bf16, never half-written; rerunning
finishes the job. Non-float tensors and tensors already bf16 are untouched.

    cast_bf16.py <model dir>
"""

from __future__ import annotations

import json
import os
import pathlib
import sys


def cast_dir(d: pathlib.Path) -> int:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    shards = sorted(d.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no safetensors in {d}")
    total = 0
    changed = 0
    for sh in shards:
        with safe_open(str(sh), framework="pt") as f:
            meta = f.metadata() or {}
            names = list(f.keys())
            tensors = {n: f.get_tensor(n) for n in names}
        need = any(t.dtype == torch.float32 for t in tensors.values())
        for n, t in tensors.items():
            if t.dtype == torch.float32:
                tensors[n] = t.to(torch.bfloat16)
            total += tensors[n].numel() * tensors[n].element_size()
        if need:
            tmp = sh.with_name(sh.name + ".tmp")
            save_file(tensors, str(tmp), metadata={**meta, "format": "pt"})
            os.replace(tmp, sh)
            changed += 1
        del tensors
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        j = json.loads(idx.read_text())
        j.setdefault("metadata", {})["total_size"] = total
        idx.write_text(json.dumps(j, indent=2))
    cfg = d / "config.json"
    if cfg.is_file():
        c = json.loads(cfg.read_text())

        def fix(o):
            if isinstance(o, dict):
                for k in ("torch_dtype", "dtype"):
                    if o.get(k) == "float32":
                        o[k] = "bfloat16"
                for v in o.values():
                    fix(v)
        fix(c)
        cfg.write_text(json.dumps(c, indent=2))
    print(f"cast_bf16: {changed}/{len(shards)} shards cast, {total / 1e9:.1f} GB now")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    raise SystemExit(cast_dir(pathlib.Path(sys.argv[1])))
