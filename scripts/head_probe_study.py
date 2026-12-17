#!/usr/bin/env python3
"""Which readout of the marker state forecasts best? Layer x pooling x fit.

Teacher-forced on fixed chains (no generation), one SFT'd marker backbone
and one fold:

  train  head_rows_truth.jsonl   every candidate chain of every TRAIN event,
                                 target p_after
  test   readout_heldout.jsonl   held-out events' chains

FEATURES, per row, from several decoder depths (hidden_states[k]; the last
is after the final norm -- what the current head reads):
  at     the state predicting the last <|prob|> (the current head's input)
  last8  mean of the 8 states ending there ("</think>\\n\\n<probability>")
  resp   mean over every response state up to there
  on     the state AT the last <|prob|>: the marker as a learned query, its
         own embedding attending over the whole context (2026-12-14)

FITS, each a linear map of the standardised feature, lam by grouped
(cluster_id) 3-fold CV on train only:
  brier    sigmoid(w.z+b) by squared error -- the current head's objective
  kl       soft-label logistic regression: mean CE = KL(y||p) + const, the
           metric itself
  logit    least squares on logit(clip(y)): the "logit link" alternative

Reported: held-out KL/hold (mean KL(p_after||p) / mean KL(p_after||p_before))
beside the chains' own written number on the same rows.

    head_probe_study.py extract --model-dir M --data D --out F.pt
    head_probe_study.py fit --features F.pt --out R.json
    head_probe_study.py own --features F.pt --own S.pt --out R.json

OWN: the post-training eval head. Fit on the train fold's fixed chains
(as above, lam by cluster CV on train only, pool "at"), then read on the
model's OWN held-out completions -- the states the eval read
(eval_market_update.py --dump-states). A row with no marker scores as
p_before, as the eval scores it. Per-row predictions are written so the
arms can be rescored on a common row set.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

POOLS = ("at", "last8", "resp", "on")
DEPTHS = (0.25, 0.5, 0.625, 0.75, 0.875, 1.0)
LAMBDAS = tuple(10.0 ** k for k in range(-2, 8))   # 1e-2 .. 1e7; 1e3 was binding (342255-9)
EPS = 0.01


def extract(a) -> int:
    import torch
    from transformers import AutoModel, AutoTokenizer

    from prob_token.infer_readout import marker_id
    from prob_token.sft_dataset import encode, end_of_turn

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModel.from_pretrained(a.model_dir, dtype=torch.bfloat16).to("cuda").eval()
    mid = marker_id(tok)
    end = end_of_turn(tok)
    n_layers = model.config.get_text_config().num_hidden_layers   # gemma-4 keeps it in text_config
    layers = sorted({max(1, round(d * n_layers)) for d in DEPTHS})
    out = {"layers": layers, "pools": POOLS}
    for split, fname in (("train", "head_rows_truth.jsonl"), ("test", "readout_heldout.jsonl")):
        rows = [json.loads(l) for l in open(pathlib.Path(a.data) / fname) if l.strip()]
        F, meta, skipped = [], [], 0
        for i, r in enumerate(rows):
            ids, _ = encode(tok, r["prompt"], r["response"], end=end, today=r.get("today"))
            if len(ids) > a.max_len:
                skipped += 1
                continue
            hits = [k for k, t in enumerate(ids) if t == mid]
            if not hits or hits[-1] < 2:
                skipped += 1
                continue
            m = hits[-1]
            ptoks = len(encode(tok, r["prompt"], "", end="", today=r.get("today"))[0])
            with torch.no_grad():
                hs = model(input_ids=torch.tensor([ids], device="cuda"),
                           output_hidden_states=True).hidden_states
            if len(hs) != n_layers + 1:
                raise RuntimeError(f"{len(hs)} hidden states for {n_layers} layers")
            feats = []
            for L in layers:
                h = hs[L][0]
                at = h[m - 1]
                last8 = h[max(0, m - 8):m].mean(0)
                resp = h[min(ptoks, m - 1):m].mean(0)
                on = h[m]
                feats.append(torch.stack([at, last8, resp, on]).float().cpu().half())
            F.append(torch.stack(feats))                 # (n_layers, len(POOLS), H)
            meta.append({k: r[k] for k in ("cluster_id", "p_before", "p_after", "own")})
            if (i + 1) % 200 == 0:
                print(f"  {split} {i + 1}/{len(rows)}", flush=True)
        out[split] = {"X": torch.stack(F), "meta": meta, "skipped": skipped}
        print(f"{split}: {len(meta)} rows, {skipped} skipped", flush=True)
    torch.save(out, a.out)
    return 0


# ----------------------------------------------------------------- fitting

def _kl(y, p):
    import torch
    from prob_token.pt_rl_signals import CLAMP
    t = y.clamp(CLAMP, 1 - CLAMP)
    p = p.clamp(CLAMP, 1 - CLAMP)
    return t * torch.log(t / p) + (1 - t) * torch.log((1 - t) / (1 - p))


def _fit(kind, Z, y, lam):
    """Returns predict(Z') -> p. Z already standardised; bias unpenalised."""
    import torch
    n, d = Z.shape
    yc = y.clamp(EPS, 1 - EPS)
    Z1 = torch.cat([Z, torch.ones(n, 1, dtype=Z.dtype)], 1)
    pen = torch.ones(d + 1, dtype=Z.dtype); pen[-1] = 0.0
    if kind == "logit":
        t = torch.log(yc / (1 - yc))
        A = Z1.T @ Z1 / n + lam * torch.diag(pen) * 1e-2
        w = torch.linalg.solve(A, Z1.T @ t / n)
        return _predictor(w)
    w = torch.zeros(d + 1, dtype=Z.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, history_size=20, tolerance_grad=1e-9,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        f = (Z1 @ w).clamp(-8, 8)
        if kind == "kl":
            loss = (torch.nn.functional.softplus(f) - yc * f).mean()
        else:
            loss = ((torch.sigmoid(f) - yc) ** 2).mean()
        loss = loss + lam * 1e-2 * (pen * w * w).sum() / d
        loss.backward()
        return loss

    opt.step(closure)
    return _predictor(w.detach())


def _predictor(w):
    """predict(Z') -> p for weights w (d + 1, bias last); w kept as .w."""
    import torch

    def pr(Zt):
        return torch.sigmoid((torch.cat([Zt, torch.ones(len(Zt), 1, dtype=Zt.dtype)], 1) @ w).clamp(-8, 8))
    pr.w = w
    return pr


def fit(a) -> int:
    import torch
    torch.set_num_threads(a.threads)
    blob = torch.load(a.features, weights_only=False)
    tr, te = blob["train"], blob["test"]
    ytr = torch.tensor([m["p_after"] for m in tr["meta"]], dtype=torch.float64)
    yte = torch.tensor([m["p_after"] for m in te["meta"]], dtype=torch.float64)
    pb = torch.tensor([m["p_before"] for m in te["meta"]], dtype=torch.float64)
    own = torch.tensor([m["own"] for m in te["meta"]], dtype=torch.float64)
    hold = float(_kl(yte, pb).mean())
    groups = [m["cluster_id"] for m in tr["meta"]]
    uniq = sorted(set(groups))
    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(uniq), generator=gen).tolist()
    fold_of = {uniq[j]: i % 3 for i, j in enumerate(perm)}
    cvf = torch.tensor([fold_of[g] for g in groups])
    res = {"n_train": len(ytr), "n_test": len(yte),
           "own_kl_hold": float(_kl(yte, own).mean()) / hold, "cells": []}
    for li, L in enumerate(blob["layers"]):
        for pi, pool in enumerate(blob["pools"]):
            Xtr = tr["X"][:, li, pi].double()
            Xte = te["X"][:, li, pi].double()
            mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
            Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
            for kind in ("brier", "kl", "logit"):
                best = None
                for lam in LAMBDAS:
                    cv = 0.0
                    for j in range(3):
                        m = cvf != j
                        pr = _fit(kind, Ztr[m], ytr[m], lam)
                        cv += float(_kl(ytr[~m], pr(Ztr[~m])).sum())
                    if best is None or cv < best[0]:
                        best = (cv, lam)
                pr = _fit(kind, Ztr, ytr, best[1])
                p = pr(Zte)
                cell = {"layer": L, "pool": pool, "fit": kind, "lam": best[1],
                        "cv_kl": best[0] / len(ytr),          # train-only, for selection
                        "kl_hold": float(_kl(yte, p).mean()) / hold,
                        "train_kl_hold": float(_kl(ytr, pr(Ztr)).mean())
                        / float(_kl(ytr, torch.tensor([m["p_before"] for m in tr["meta"]],
                                                      dtype=torch.float64)).mean())}
                res["cells"].append(cell)
                print(f"L{L:>3} {pool:<6} {kind:<6} lam {best[1]:<7g} "
                      f"KL/hold {cell['kl_hold']:.3f}", flush=True)
    res["layers"] = blob["layers"]
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


def _cv_select(kind, Ztr, ytr, cvf):
    best = None
    for lam in LAMBDAS:
        cv = 0.0
        for j in range(3):
            m = cvf != j
            pr = _fit(kind, Ztr[m], ytr[m], lam)
            cv += float(_kl(ytr[~m], pr(Ztr[~m])).sum())
        if best is None or cv < best[0]:
            best = (cv, lam)
    return best[1], best[0] / len(ytr), _fit(kind, Ztr, ytr, best[1])


def own(a) -> int:
    import torch
    torch.set_num_threads(a.threads)
    blob = torch.load(a.features, weights_only=False)
    ow = torch.load(a.own, weights_only=False)
    tr = blob["train"]
    ytr, cvf = _train_folds(tr)
    pb = torch.tensor(ow["p_before"], dtype=torch.float64)
    pa = torch.tensor(ow["p_after"], dtype=torch.float64)
    have = [x is not None for x in ow["X"]]
    hold = float(_kl(pa, pb).mean())
    pi = list(blob["pools"]).index("at")
    res = {"n_train": len(ytr), "n_own": len(pa), "n_missing": have.count(False),
           "event_id": ow["event_id"], "p_before": ow["p_before"], "p_after": ow["p_after"],
           "cells": []}
    for k, L in enumerate(ow["layers"]):
        if L not in blob["layers"]:
            print(f"layer {L} not in the train features; skipped", flush=True)
            continue
        li = list(blob["layers"]).index(L)
        Xtr = tr["X"][:, li, pi].double()
        mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
        Ztr = (Xtr - mu) / sd
        idx = [i for i, h in enumerate(have) if h]
        Xo = torch.stack([ow["X"][i][k] for i in idx]).double()
        Zo = (Xo - mu) / sd
        for kind in ("brier", "kl"):
            lam, cv_kl, pr = _cv_select(kind, Ztr, ytr, cvf)
            p = pb.clone()
            p[idx] = pr(Zo)
            cell = {"layer": L, "pool": "at", "fit": kind, "lam": lam, "cv_kl": cv_kl,
                    "kl_hold": float(_kl(pa, p).mean()) / hold, "p": p.tolist()}
            res["cells"].append(cell)
            print(f"own L{L:>3} at {kind:<6} lam {lam:<7g} KL/hold {cell['kl_hold']:.3f}", flush=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


def _train_folds(tr):
    """Targets and the cluster 3-fold assignment own() and export() share."""
    import torch
    ytr = torch.tensor([m["p_after"] for m in tr["meta"]], dtype=torch.float64)
    groups = [m["cluster_id"] for m in tr["meta"]]
    uniq = sorted(set(groups))
    perm = torch.randperm(len(uniq), generator=torch.Generator().manual_seed(0)).tolist()
    fold_of = {uniq[j]: i % 3 for i, j in enumerate(perm)}
    return ytr, torch.tensor([fold_of[g] for g in groups])


def export(a) -> int:
    """Write the train-fold head at one layer as a loadable prob_head*.pt:
    ScalarSigmoidHead with the study's per-channel standardisation as a fixed
    prenorm and spec["layer"], so the RL worker, the per-step refit and the
    eval all read the state it was fit on. Same fit and lam selection as
    own(): pool "at", lam by cluster 3-fold CV on train only."""
    import torch

    from prob_token.heads import ScalarSigmoidHead
    torch.set_num_threads(a.threads)
    blob = torch.load(a.features, weights_only=False)
    if a.layer not in blob["layers"]:
        print(f"FATAL: layer {a.layer} not in the features ({blob['layers']})")
        return 1
    tr = blob["train"]
    if a.exclude_clusters:
        # Selection data must not be fit on: drop the clusters listed (the
        # SFT-val slice, when the head will be scored on it).
        drop = {json.loads(l)["cluster_id"] for l in open(a.exclude_clusters) if l.strip()}
        keep = [i for i, m in enumerate(tr["meta"]) if m["cluster_id"] not in drop]
        print(f"export: dropping {len(tr['meta']) - len(keep)} rows in {len(drop)} "
              f"excluded clusters, fitting on {len(keep)}", flush=True)
        tr = {**tr, "X": tr["X"][keep], "meta": [tr["meta"][i] for i in keep]}
    ytr, cvf = _train_folds(tr)
    li = list(blob["layers"]).index(a.layer)
    if a.pool not in blob["pools"]:
        print(f"FATAL: pool {a.pool} not in the features ({blob['pools']})")
        return 1
    pi = list(blob["pools"]).index(a.pool)
    Xtr = tr["X"][:, li, pi].double()
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    Ztr = (Xtr - mu) / sd
    lam, cv_kl, pr = _cv_select(a.fit, Ztr, ytr, cvf)
    w = pr.w
    H = Xtr.shape[1]
    head = ScalarSigmoidHead(H, prenorm="standardize")
    with torch.no_grad():
        head.prenorm.mean.copy_(mu.float())
        head.prenorm.inv_std.copy_((1.0 / sd).float())
        head.proj.weight.copy_(w[:-1].reshape(1, -1).float())
        head.proj.bias.fill_(float(w[-1]))
    # the written head must reproduce the fit it carries
    got = head.double()(Xtr, sample=False).probability.reshape(-1)
    gap = float((got - pr(Ztr)).abs().max())
    if gap > 1e-4:
        print(f"FATAL: exported head disagrees with its fit by {gap:.2e}")
        return 1
    head = head.float()
    spec = {"variant": "scalar_sigmoid", "class": "ScalarSigmoidHead",
            "hidden_size": int(H), "prenorm": "standardize", "layer": int(a.layer),
            "read_at": {"at": "before", "on": "marker"}[a.pool],
            "objective": a.fit,
            "fit": {"lam": lam, "cv_kl": cv_kl, "n_train": int(len(ytr)),
                    "features": str(a.features),
                    "excluded_clusters": a.exclude_clusters}}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": head.state_dict(), "spec": spec}, a.out)
    print(f"export L{a.layer} {a.pool} {a.fit} lam {lam:g} cv_kl {cv_kl:.4f} "
          f"||w|| {float(head.proj.weight.norm()):.4f} -> {a.out}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--model-dir", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--max-len", type=int, default=18432)
    f = sub.add_parser("fit")
    f.add_argument("--features", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--threads", type=int, default=8)
    o = sub.add_parser("own")
    o.add_argument("--features", required=True)
    o.add_argument("--own", required=True)
    o.add_argument("--out", required=True)
    o.add_argument("--threads", type=int, default=8)
    x = sub.add_parser("export")
    x.add_argument("--features", required=True)
    x.add_argument("--layer", type=int, required=True)
    x.add_argument("--fit", choices=("brier", "kl"), default="brier")
    x.add_argument("--pool", choices=("at", "on"), default="at",
                   help="at: the state predicting the marker; on: the state AT it")
    x.add_argument("--out", required=True)
    x.add_argument("--threads", type=int, default=8)
    x.add_argument("--exclude-clusters", default=None,
                   help="jsonl whose rows' cluster_id are left out of the fit")
    a = ap.parse_args(argv)
    return {"extract": extract, "fit": fit, "own": own, "export": export}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
