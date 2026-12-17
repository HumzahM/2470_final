#!/usr/bin/env python3
"""Marker hidden states for several row files, sharded over every GPU.

The head half of the SFT study used to run as a separate 1-GPU job per fold
that re-staged the SFT'd backbone from bll01 and read the same chains three
times (two head fits, then the readout check): 2.9 h per 27B fold on an
H200, while the 8-GPU SFT allocation that produced the backbone had already
gone idle pushing it. Now the SFT job does it in place: one worker per GPU,
each loads the backbone once and reads its slice of every file, and the
slices are merged into caches that fit_prob_head.py (``--features-cache``)
and readout_check.py (``--features-cache``) consume without a GPU.

    marker_features.py extract --model-dir M --shard I --nshards N \\
        --max-len L --rows a.jsonl b.jsonl --out-prefix DIR/part
    marker_features.py merge --model-dir M --nshards N --max-len L \\
        --rows a.jsonl b.jsonl --out-prefix DIR/part --caches A.pt B.pt

A merged cache carries exactly the key fit_prob_head.py would compute for
``--chat-format --max-len L --examples <rows>``, so it is reused, not refit.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _part(prefix: str, rows: str, shard: int) -> pathlib.Path:
    return pathlib.Path(f"{prefix}.{pathlib.Path(rows).stem}.{shard}.pt")


def fit_args(max_len: int):
    """The fit_prob_head.py arguments the key depends on, as the SFT job passes them."""
    return types.SimpleNamespace(limit=None, max_len=max_len, anchor_text=None,
                                 keep_dither=False, chat_format=True)


def extract(a) -> int:
    import torch
    from transformers import AutoModel, AutoTokenizer

    from fit_prob_head import extract_features_chat, load_examples
    from prob_token.infer_readout import marker_id

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(a.model_dir, dtype=torch.bfloat16).to("cuda").eval()
    mid = marker_id(tok)
    for rows_path in a.rows:
        rows = load_examples(pathlib.Path(rows_path), None)
        idx = list(range(a.shard, len(rows), a.nshards))
        mine = [rows[i] for i in idx]
        kept, groups = [], []
        if mine:
            with torch.no_grad():
                try:
                    feats, _t, skipped = extract_features_chat(
                        model, tok, mine, mid, "cuda", 1, a.max_len,
                        groups=groups, kept=kept)
                except SystemExit:          # no row in this slice had a marker
                    feats, skipped = torch.zeros(0, 0), len(mine)
        else:
            feats, skipped = torch.zeros(0, 0), 0
        torch.save({"feats": feats, "kept": [idx[k] for k in kept],
                    "groups": groups, "skipped": skipped},
                   _part(a.out_prefix, rows_path, a.shard))
        print(f"shard {a.shard}/{a.nshards} {rows_path}: {len(kept)} read, {skipped} skipped",
              flush=True)
    return 0


def merge(a) -> int:
    import torch

    from fit_prob_head import features_key, head_target_bucket, load_examples

    if len(a.caches) != len(a.rows):
        raise SystemExit("--caches must name one output per --rows file")
    for rows_path, cache in zip(a.rows, a.caches):
        rows = load_examples(pathlib.Path(rows_path), None)
        parts = [torch.load(_part(a.out_prefix, rows_path, s), weights_only=True)
                 for s in range(a.nshards)]
        trip = sorted((k, f, g) for p in parts
                      for k, f, g in zip(p["kept"], p["feats"], p["groups"]))
        if not trip:
            raise SystemExit(f"no row of {rows_path} carried the marker")
        kept = [k for k, _, _ in trip]
        blob = {
            "feats": torch.stack([f for _, f, _ in trip]),
            "targets": torch.tensor([head_target_bucket(rows[k], undither=True) for k in kept]),
            "skipped": sum(p["skipped"] for p in parts),
            "groups": [g for _, _, g in trip],
            "kept": kept,
            "key": features_key(fit_args(a.max_len), pathlib.Path(a.model_dir),
                                pathlib.Path(rows_path)),
        }
        torch.save(blob, cache)
        print(f"merged {rows_path}: {len(kept)}/{len(rows)} rows -> {cache}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--model-dir", required=True)
        p.add_argument("--rows", nargs="+", required=True)
        p.add_argument("--out-prefix", required=True)
        p.add_argument("--nshards", type=int, required=True)
        p.add_argument("--max-len", type=int, required=True)
        if name == "extract":
            p.add_argument("--shard", type=int, required=True)
        else:
            p.add_argument("--caches", nargs="+", required=True)
    a = ap.parse_args(argv)
    return extract(a) if a.cmd == "extract" else merge(a)


if __name__ == "__main__":
    raise SystemExit(main())
