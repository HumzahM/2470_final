#!/usr/bin/env python3
"""How well does a prob-token head read the model's belief, on held-out chains?

Teacher-forced, no generation: every held-out candidate chain (the untrained
model's own reasoning, sampled for the fold's HELD-OUT events) is fed to the
SFT'd marker backbone with its answer span forced to
``<probability><|prob|></probability>``, and each head is read at the state
predicting the marker -- the position the eval and the RL reward read.

Two questions, kept apart because they fail differently:

  fidelity   does the head recover the number THAT CHAIN wrote?
             (RMS and correlation vs ``own``). A readout that cannot do this
             is not carrying the model's belief, whatever it scores.
  forecast   KL(p_after || p) / hold, beside the same for the chain's own
             written number. The text arm on these chains scores ``own``; a
             head that beats it is adding information, one that loses is
             losing it.

    readout_check.py --model-dir <sft marker dir> --rows readout_heldout.jsonl \\
        --heads prob_head.pt prob_head_all8own.pt prob_head_all8truth.pt
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics as st
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def summarize(p, own, p_after, p_before):
    from prob_token.gold_reward import gold_kl
    hold = st.mean(gold_kl(a, b) for a, b in zip(p_after, p_before))
    rms = math.sqrt(st.mean((x - y) ** 2 for x, y in zip(p, own)))
    try:
        corr = st.correlation(p, own)
    except st.StatisticsError:
        corr = float("nan")
    return {
        "n": len(p),
        "rms_vs_own": rms,
        "corr_vs_own": corr,
        "kl_hold": st.mean(gold_kl(a, x) for a, x in zip(p_after, p)) / hold,
        "own_kl_hold": st.mean(gold_kl(a, x) for a, x in zip(p_after, own)) / hold,
        "mean_abs_update": st.mean(abs(x - b) for x, b in zip(p, p_before)),
        "own_mean_abs_update": st.mean(abs(x - b) for x, b in zip(own, p_before)),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--heads", nargs="+", required=True)
    ap.add_argument("--max-len", type=int, default=18432)
    ap.add_argument("--out", default=None)
    ap.add_argument("--features-cache", default=None,
                    help="features of --rows from marker_features.py merge; "
                         "skips the GPU pass")
    a = ap.parse_args(argv)

    import torch

    from prob_token.infer_readout import load_head

    rows = [json.loads(l) for l in open(a.rows) if l.strip()]
    if a.features_cache:
        blob = torch.load(a.features_cache, weights_only=True)
        if len(blob["kept"]) and max(blob["kept"]) >= len(rows):
            raise SystemExit(f"{a.features_cache} was not extracted from {a.rows}")
        feats, skipped = blob["feats"], blob["skipped"]
        kept = [rows[k] for k in blob["kept"]]
    else:
        from transformers import AutoModel, AutoTokenizer

        from fit_prob_head import extract_features_chat
        from prob_token.infer_readout import marker_id
        tok = AutoTokenizer.from_pretrained(a.model_dir)
        # AutoModel, exactly as fit_prob_head loads it: the same last_hidden_state
        # the heads were fitted on, so a fidelity gap is the head's, not ours.
        model = AutoModel.from_pretrained(a.model_dir, dtype=torch.bfloat16).to("cuda").eval()
        idx: list = []
        feats, _t, skipped = extract_features_chat(
            model, tok, rows, marker_id(tok), "cuda", 1, a.max_len, kept=idx)
        kept = [rows[k] for k in idx]
    print(f"{len(kept)} held-out candidates read ({skipped} skipped) "
          f"over {len({r['event_id'] for r in kept})} events")
    own = [float(r["own"]) for r in kept]
    pa = [float(r["p_after"]) for r in kept]
    pb = [float(r["p_before"]) for r in kept]
    out = {}
    print(f"  {'head':<26} {'rms vs own':>10} {'corr':>6} {'KL/hold':>8} "
          f"{'own KL/hold':>11} {'|upd|':>6} {'own |upd|':>9}")
    for h in a.heads:
        path = pathlib.Path(a.model_dir) / h
        if not path.is_file():
            print(f"  {h:<26} (absent)")
            continue
        head, _spec = load_head(path)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        head = head.to(dev, dtype=torch.float32)
        with torch.no_grad():
            p = head(feats.to(dev, torch.float32), sample=False).probability.reshape(-1).tolist()
        s = summarize(p, own, pa, pb)
        out[h] = s
        print(f"  {h:<26} {s['rms_vs_own']:>10.4f} {s['corr_vs_own']:>6.3f} "
              f"{s['kl_hold']:>8.4f} {s['own_kl_hold']:>11.4f} "
              f"{s['mean_abs_update']:>6.3f} {s['own_mean_abs_update']:>9.3f}")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
