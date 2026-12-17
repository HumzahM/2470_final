#!/usr/bin/env python3
"""Learn the <|prob|> embedding as a QUERY: the backbone frozen, only the
marker's input row (and a linear head) trained, teacher-forced on fixed chains.

The head reads the layer-L state AT the marker. That state's input is the
marker's embedding, and its attention looks back over the prompt and the
whole chain -- so the embedding decides what the readout looks for. This fits
it, and nothing else:

  trained   delta (H,), added to the marker's input embedding row
            (the head is the exported ridge probe, refit each round, never stepped)
  frozen    every backbone weight, including the output embeddings

Nothing on the output side moves, so the model cannot learn to emit the
marker (the marker-only SFT's failure, job 360592). The marker's input row
reaches only positions at and after it, which no generation reads.

  train  head_rows_truth.jsonl   the train fold's chains, target p_after
  val    a cluster-held-out fifth of train: the round is chosen on its KL
  test   readout_heldout.jsonl   held-out events' chains, reported only

Reports KL/hold on val and test for the init (delta = 0) and the fitted
query. Writes --out: {"row": e0 + delta (H,), "e0", "delta", "layer",
"marker_id", "metrics"} -- the row to install into the model's input
embeddings (apply_query_row). The head here is a selection device only: the
RL starting head is refit afterwards by head_probe_study.py export --pool on,
on the model with the row installed, as every other head is.

    fit_query.py fit --model-dir M --data D --layer L --out Q.pt
    fit_query.py apply --model-dir M --query Q.pt
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CLAMP = 1e-3


def _kl(y, p):
    import torch
    y = y.clamp(CLAMP, 1 - CLAMP)
    p = p.clamp(CLAMP, 1 - CLAMP)
    return y * torch.log(y / p) + (1 - y) * torch.log((1 - y) / (1 - p))


def _rows(path, tok, end, max_len, mid):
    from prob_token.sft_dataset import encode
    out, skipped = [], 0
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        ids, _ = encode(tok, r["prompt"], r["response"], end=end, today=r.get("today"))
        hits = [k for k, t in enumerate(ids) if t == mid]
        if len(ids) > max_len or not hits:
            skipped += 1
            continue
        m = hits[-1]
        out.append({"ids": ids[: m + 1], "m": m, "y": float(r["p_after"]),
                    "pb": float(r["p_before"]), "cluster": r["cluster_id"]})
    return out, skipped


def split_val(rows, frac=0.2, seed=0):
    """(train, val) with whole clusters on one side."""
    cl = sorted({r["cluster"] for r in rows})
    random.Random(seed).shuffle(cl)
    val = set(cl[: max(1, round(frac * len(cl)))])
    return [r for r in rows if r["cluster"] not in val], [r for r in rows if r["cluster"] in val]


class Query:
    """The frozen model truncated at layer L, with a trainable marker delta."""

    def __init__(self, model_dir, layer, device="cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        from prob_token.infer_readout import marker_id
        from prob_token.sft_dataset import end_of_turn
        from prob_token.verl09_marker import find_decoder_layers

        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.end = end_of_turn(self.tok)
        self.mid = marker_id(self.tok)
        m = AutoModel.from_pretrained(model_dir, dtype=torch.bfloat16 if device != "cpu" else torch.float32).to(device)
        m.eval()
        for q in m.parameters():
            q.requires_grad_(False)
        name, layers = find_decoder_layers(m)
        n = len(layers)
        if not 1 <= layer < n:
            raise SystemExit(f"FATAL: layer {layer} outside 1..{n - 1}")
        # layers past L never run: their output is not read
        del layers[layer:]
        self.captured = None

        def grab(_m, _i, out):
            self.captured = out[0] if isinstance(out, tuple) else out
        layers[layer - 1].register_forward_hook(grab)
        emb = m.get_input_embeddings()
        self.e0 = emb.weight[self.mid].detach().float().clone()
        H = self.e0.shape[0]
        self.delta = torch.zeros(H, device=device, requires_grad=True)

        def add(_m, inp, out):
            mask = (inp[0] == self.mid).unsqueeze(-1).to(out.dtype)
            return out + mask * self.delta.to(out.dtype)
        emb.register_forward_hook(add)
        if hasattr(m, "gradient_checkpointing_enable"):
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.train()          # checkpointing is active only in train mode; no dropout in these models
        self.model, self.layer, self.device, self.H = m, layer, device, H

    def state(self, row):
        """The layer-L state AT the marker (grad flows to delta)."""
        import torch
        ids = torch.tensor([row["ids"]], device=self.device)
        self.model(input_ids=ids, use_cache=False)
        h = self.captured[0, row["m"]].float()
        self.captured = None
        return h


def fit(a) -> int:
    """Alternating rounds. Each round: the layer-L states AT the marker for
    train and val under the current query; the ridge head refit on train
    exactly as head_probe_study.py export fits the RL starting head (brier,
    standardised, lam by cluster 3-fold CV in round 0 and then held); val
    KL/hold scored; then --steps gradient steps on the query alone against
    that head (soft-label cross-entropy = KL + const, the RL reward's metric).
    The best val round's query is kept; round 0 is the init (delta = 0)."""
    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    import head_probe_study as hps
    torch.manual_seed(a.seed)
    q = Query(a.model_dir, a.layer, device=a.device)
    data = pathlib.Path(a.data)
    train_all, sk1 = _rows(data / "head_rows_truth.jsonl", q.tok, q.end, a.max_len, q.mid)
    test, sk2 = _rows(data / "readout_heldout.jsonl", q.tok, q.end, a.max_len, q.mid)
    train, val = split_val(train_all, seed=a.seed)
    print(f"rows train {len(train)} val {len(val)} test {len(test)} (skipped {sk1}+{sk2}); "
          f"H {q.H} layer {a.layer} ||e0|| {float(q.e0.norm()):.4f}", flush=True)
    e0n = float(q.e0.norm())
    ytr = torch.tensor([r["y"] for r in train], dtype=torch.float64)
    cl = sorted({r["cluster"] for r in train})
    perm = torch.randperm(len(cl), generator=torch.Generator().manual_seed(0)).tolist()
    fold_of = {cl[j]: i % 3 for i, j in enumerate(perm)}
    cvf = torch.tensor([fold_of[r["cluster"]] for r in train])

    def states(rows):
        with torch.no_grad():
            return torch.stack([q.state(r).double().cpu() for r in rows])

    def kl_hold(rows, p):
        y = torch.tensor([r["y"] for r in rows], dtype=torch.float64)
        pb = torch.tensor([r["pb"] for r in rows], dtype=torch.float64)
        return float(hps._kl(y, p).sum() / hps._kl(y, pb).sum())

    lam = None
    best = None
    opt = torch.optim.Adam([q.delta], lr=a.lr_query)
    for rnd in range(a.rounds + 1):
        Ftr = states(train)
        mu, sd = Ftr.mean(0), Ftr.std(0).clamp_min(1e-6)
        Ztr = (Ftr - mu) / sd
        if lam is None:
            lam, cv_kl, pr = hps._cv_select("brier", Ztr, ytr, cvf)
            print(f"lam {lam:g} (cluster CV on train, round 0) cv_kl {cv_kl:.4f}", flush=True)
        else:
            pr = hps._fit("brier", Ztr, ytr, lam)
        v = kl_hold(val, pr((states(val) - mu) / sd))
        rel = float(q.delta.norm()) / e0n
        print(f"round {rnd} val KL/hold {v:.4f} ||delta||/||e0|| {rel:.3f}", flush=True)
        if best is None or v < best[0]:
            best = (v, q.delta.detach().clone(), rnd, mu, sd, pr)
        if rnd == 0:
            init = best
        if rnd == a.rounds:
            break
        w = pr.w.detach().to(q.device, torch.float32)
        mu_d, sd_d = mu.to(q.device, torch.float32), sd.to(q.device, torch.float32)
        order = list(range(len(train)))
        random.Random(a.seed * 1000 + rnd).shuffle(order)
        for k in range(a.steps):
            opt.zero_grad()
            loss_t = 0.0
            for i in (order[(k * a.accum + t) % len(order)] for t in range(a.accum)):
                r = train[i]
                y = torch.tensor(r["y"], device=q.device).clamp(0.01, 0.99)
                z = ((q.state(r) - mu_d) / sd_d) @ w[:-1] + w[-1]
                p = torch.sigmoid(z.clamp(-8, 8)).clamp(CLAMP, 1 - CLAMP)
                ce = -(y * torch.log(p) + (1 - y) * torch.log(1 - p))
                (ce / a.accum).backward()
                loss_t += float(ce.detach()) / a.accum
            (a.l2_query * (q.delta * q.delta).sum() / (e0n ** 2)).backward()
            opt.step()
        print(f"round {rnd} last-step loss {loss_t:.4f}", flush=True)

    def test_score(entry):
        with torch.no_grad():
            q.delta.copy_(entry[1])
        _, _, _, mu, sd, pr = entry
        return kl_hold(test, pr((states(test) - mu) / sd))
    t0 = test_score(init)
    t1 = test_score(best)                    # leaves the best query installed
    metrics = {"val_init": init[0], "test_init": t0, "val_query": best[0], "test_query": t1,
               "best_round": best[2], "lam": lam,
               "delta_rel_norm": float(best[1].norm()) / e0n,
               "n_train": len(train), "n_val": len(val), "n_test": len(test)}
    print("RESULT " + json.dumps(metrics), flush=True)
    d = best[1].float().cpu()
    torch.save({"row": (q.e0.cpu() + d), "e0": q.e0.cpu(), "delta": d, "layer": a.layer,
                "marker_id": q.mid, "metrics": metrics, "args": vars(a)}, a.out)
    print(f"wrote {a.out}", flush=True)
    return 0


def apply(a) -> int:
    """Install the fitted row into the model's input embeddings, in place, in
    the safetensors shard that holds them. Refuses a model whose current row
    is neither e0 (fresh copy) nor the fitted row (already applied)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    d = pathlib.Path(a.model_dir)
    cfg = json.loads((d / "config.json").read_text())
    if cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings", False)):
        raise SystemExit("FATAL: tied embeddings: the query row would also change the output layer")
    blob = torch.load(a.query, map_location="cpu", weights_only=False)
    idx = d / "model.safetensors.index.json"
    shards = (sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists()
              else ["model.safetensors"])
    for sh in shards:
        f = d / sh
        with safe_open(str(f), "pt") as fh:
            keys = [k for k in fh.keys() if k.endswith("embed_tokens.weight")]
            if not keys:
                continue
            if len(keys) != 1:
                raise SystemExit(f"FATAL: {len(keys)} embed_tokens tensors in {sh}")
            meta = fh.metadata()
            tensors = {k: fh.get_tensor(k) for k in fh.keys()}
        E = tensors[keys[0]]
        mid = int(blob["marker_id"])
        cur = E[mid].float()
        row = blob["row"].to(E.dtype)
        if torch.equal(E[mid], row):
            print(f"already applied: {keys[0]}[{mid}] in {sh}")
            return 0
        if (cur - blob["e0"]).abs().max() > 1e-2 * max(1.0, float(blob["e0"].abs().max())):
            raise SystemExit(f"FATAL: {keys[0]}[{mid}] is neither the init row nor the fitted one")
        E[mid] = row
        tmp = f.with_suffix(".tmp")
        save_file(tensors, str(tmp), metadata=meta)
        tmp.replace(f)
        print(f"applied query row to {keys[0]}[{mid}] in {sh} (||delta|| {float(blob['delta'].norm()):.4f})")
        return 0
    raise SystemExit(f"FATAL: no embed_tokens.weight in {d}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--model-dir", required=True)
    f.add_argument("--data", required=True)
    f.add_argument("--layer", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--max-len", type=int, default=18432)
    f.add_argument("--rounds", type=int, default=5)
    f.add_argument("--steps", type=int, default=30, help="query steps per round")
    f.add_argument("--accum", type=int, default=16)
    f.add_argument("--lr-query", type=float, default=1e-3)
    f.add_argument("--l2-query", type=float, default=1e-2)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--device", default="cuda")
    p = sub.add_parser("apply")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--query", required=True)
    a = ap.parse_args(argv)
    return {"fit": fit, "apply": apply}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
