#!/usr/bin/env python3
"""Fit the marker arm's readout head on frozen hidden states.

Why the marker arm needs this and the others do not
---------------------------------------------------
``prob_bucket`` puts its value in the text, as a grid token, so next-token
cross-entropy teaches it and upstream's SFT trainer is sufficient.
``prob_marker`` does not: its completion holds the bare ``<|prob|>`` token and
the number lives only in ``target_bucket``. Cross-entropy over tokens cannot
teach a value that is not among the tokens.

So the marker arm's warm start is two stages:

  1. SFT (upstream's ``fsdp_sft_trainer``, unmodified) teaches the FORMAT --
     emit ``<|prob|>`` where a decimal used to be.
  2. This script teaches the VALUE, by fitting the head against
     ``target_bucket`` on hidden states extracted from the warm-started model.

Stage 2 is cheap and well-posed because the backbone is frozen: the features are
computed once and the fit is a 4096 -> 1001 readout over a few thousand cached
vectors. Keeping it separate is also what keeps the backbone's training path
upstream's code rather than ours.

Which hidden state
------------------
``h_{t-1}``: the state at the position that *predicts* the marker, not the one
where the marker is the input. That is ``readout.readout_positions``' shift, and
it is the state the in-rollout head reads at ``compute_logits`` -- so the head
is fitted on exactly the distribution it will see at rollout time. Fitting on
``h_t`` instead would train it on features it never receives in generation.

The gate this is aimed at
-------------------------
After this, the arm must reproduce the baseline's forecast: quantisation and
dither aside, the Brier score must not get worse. The script reports the
expected-``p`` error against the target directly, which is the quantity that
feeds Brier, so a failure is visible here rather than three hours later.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import math
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402


def features_key(args, model_dir: pathlib.Path, examples: pathlib.Path) -> dict:
    """Everything that changes what the extracted features ARE.

    The cache used to be keyed by its filename alone, and the filename was
    built from the arm only -- so a binary run reading
    ``head_features_prob_marker.pt`` would silently load features extracted
    from the FREE-FORM warm start, fit the head on them, and save that head
    into the binary model. The head would then be read at rollout time by a
    different backbone than the one it was fitted on: a distribution mismatch
    with no error, no warning, and nothing in the output but one line saying
    "reused cached features".

    Model identity is taken as path plus the newest weight mtime, because the
    path is stable across a RE-TRAINING of the same arm -- which is exactly
    when a stale cache is most tempting and most wrong.
    """
    weights = sorted(model_dir.glob("*.safetensors")) + sorted(model_dir.glob("*.bin"))
    newest = max((int(w.stat().st_mtime) for w in weights), default=0)
    st = examples.stat()
    return {
        "model_dir": str(model_dir.resolve()),
        "model_mtime": newest,
        "examples": str(examples.resolve()),
        "examples_size": int(st.st_size),
        "examples_mtime": int(st.st_mtime),
        "limit": args.limit,
        "max_len": args.max_len,
        "anchor_text": args.anchor_text,
        # The cache holds TARGETS as well as features, so the choice of target
        # is part of its identity.
        "keep_dither": bool(args.keep_dither),
        # The two formats build DIFFERENT token sequences, so they read h at
        # different positions; a cache from one must never serve the other.
        "chat_format": bool(getattr(args, "chat_format", False)),
    }


def head_target_bucket(row: dict, *, undither: bool) -> int:
    """Which bucket the head is fitted to predict.

    ``target_bucket`` is the DITHERED value -- the probability plus a uniform
    (-0.02, 0.02) offset, recorded per row as ``dither_offset``. The dither
    exists so the SFT sees more of the 1001-point grid than the baseline's own
    63 distinct binary forecasts cover; it is not part of what the model
    intended to say.

    For the head that distinction is decisive, because the dither is applied
    AFTER the model has spoken: no hidden state can predict it. Fitting to the
    dithered value therefore builds in an irreducible error of
    ``E|U(-0.02, 0.02)| = 0.01`` -- measured at 0.01003 over all 8281 rows --
    which is ten times the warm-start gate of 0.001. The gate was unreachable
    by construction, not by any failure of the fit.

    So the head is fitted to ``original_probability`` where it exists.
    Measured effect on the binary warm start: mean |p - target| 0.0329 ->
    0.0318, with the residual being genuine readout error rather than noise.
    """
    if undither and row.get("original_probability") is not None:
        return int(round(float(row["original_probability"]) * 1000))
    return int(row["target_bucket"])


def load_examples(path: pathlib.Path, limit: int | None) -> list[dict]:
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    missing = [r for r in rows if r.get("target_bucket") is None]
    if missing:
        raise SystemExit(
            f"{len(missing)} examples have no target_bucket. The marker arm's "
            "value lives only there, so this dataset was built before the "
            "field existed. Rebuild the data."
        )
    return rows


@torch.no_grad()
def extract_features_chat(model, tokenizer, rows, marker_id, device,
                          batch_size, max_len, *, undither=True, groups=None,
                          kept=None):
    """Features from the sequence the SFT TRAINED ON and inference PRODUCES.

    Rows are ``{prompt (raw), response, target_bucket, ...}`` as written by
    scripts/make_gold_fold_data.py. The token sequence is built by
    prob_token.sft_dataset.encode -- the generation prompt exactly as the
    eval and rollout render it, then the response, then end-of-turn -- so the
    head is fitted on h at the very position the rollout will read. The old
    path concatenated an already-templated prompt with completion text; for a
    wrapper model with its own generation prefix (gemma-4's empty thought
    channel) that is a different sequence, and a head fitted there would read
    a position the model never reaches.
    """
    from prob_token.sft_dataset import encode, end_of_turn
    end = end_of_turn(tokenizer)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    feats, targets, skipped = [], [], 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        seqs = []
        for r in batch:
            ids, _ = encode(tokenizer, r["prompt"], r["response"], end=end,
                            today=r.get("today"))
            seqs.append(ids if len(ids) <= max_len else None)
        live = [(r, s) for r, s in zip(batch, seqs) if s is not None]
        live_at = [start + j for j, s in enumerate(seqs) if s is not None]
        skipped += len(batch) - len(live)
        if not live:
            continue
        width = max(len(s) for _, s in live)
        ids = torch.full((len(live), width), pad, dtype=torch.long)
        att = torch.zeros((len(live), width), dtype=torch.long)
        for i, (_, s) in enumerate(live):
            ids[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
        hidden = model(input_ids=ids.to(device),
                       attention_mask=att.to(device)).last_hidden_state
        for i, (row, s) in enumerate(live):
            positions = [k for k, t in enumerate(s) if t == marker_id]
            at = live_at[i]
            if not positions or positions[-1] == 0:
                skipped += 1
                continue
            # the LAST marker, and t-1: the state that PREDICTS it
            feats.append(hidden[i, positions[-1] - 1].float().cpu())
            targets.append(head_target_bucket(row, undither=undither))
            if groups is not None:
                groups.append(str(row.get("cluster_id", len(groups))))
            if kept is not None:
                kept.append(at)
    if not feats:
        raise SystemExit("no example carried the marker in its response")
    return torch.stack(feats), torch.tensor(targets), skipped


def retarget(rows, target_rows, kept, *, undither=True):
    """Targets for cached features, taken from a second file of the SAME chains.

    The hidden state at the marker depends on (prompt, response) only, so
    fitting a head to a different target -- the event's p_after instead of the
    number the chain wrote -- needs no second GPU pass. The rows must match
    one for one, or the features would be paired with another chain's target.
    """
    if len(target_rows) != len(rows):
        raise SystemExit(f"--targets-from has {len(target_rows)} rows, "
                         f"--examples has {len(rows)}")
    for i, (a, b) in enumerate(zip(rows, target_rows)):
        if a["prompt"] != b["prompt"] or a["response"] != b["response"]:
            raise SystemExit(f"--targets-from row {i} is a different chain")
    return torch.tensor([head_target_bucket(target_rows[i], undither=undither)
                         for i in kept])


@torch.no_grad()
def extract_features(model, tokenizer, rows, marker_id, device, batch_size,
                     max_len, *, undither=True):
    """One forward per example; collect h at the position predicting the marker."""
    feats, targets, skipped = [], [], 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        texts = [r["prompt"] + r["target"] for r in batch]
        enc = tokenizer(texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_len).to(device)
        out = model(**enc)
        # AutoModel returns the backbone's output directly: (B, T, H),
        # post-final-norm, and no vocabulary-sized tensor is ever built.
        hidden = out.last_hidden_state
        ids = enc["input_ids"]
        for i, row in enumerate(batch):
            positions = (ids[i] == marker_id).nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                skipped += 1
                continue
            # The LAST marker, matching the parser's last-span convention, and
            # t-1 because that is the state which predicts it.
            t = int(positions[-1])
            if t == 0:
                skipped += 1
                continue
            feats.append(hidden[i, t - 1].float().cpu())
            targets.append(head_target_bucket(row, undither=undither))
        if (start // batch_size) % 20 == 0:
            print(f"    {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    return torch.stack(feats), torch.tensor(targets), skipped


#: The target grid. ``target_bucket`` indexes this, so the target probability is
#: ``bucket / (GRID_N - 1)`` regardless of the head. Reading the denominator off
#: ``head.n_buckets`` happened to work only because every head fitted so far had
#: that attribute; ScalarSigmoidHead is a deterministic scalar and has no
#: buckets at all.
GRID_N = 1001


def target_probability(bucket_targets):
    """The target probability for a batch of bucket indices."""
    return bucket_targets.to(torch.float64) / (GRID_N - 1)


def fit_target(bucket_targets):
    """What the head is FITTED toward: the target, clipped to [0.01, 0.99].

    A target of exactly 0 or 1 has no finite optimum under a sigmoid -- the
    logit runs off to the clamp -- and a saturated head reads out as a pinned
    answer. See prob_token.heads.HEAD_TARGET_EPS. The val errors below are
    measured against this same clipped target, since it is what the fit was
    asked to hit; the eval scores the arm against the true outcome.
    """
    from prob_token.heads import clip_head_target
    return clip_head_target(target_probability(bucket_targets))


def head_loss(head, feats, bucket_targets, objective="mse"):
    """Squared error on the deterministic readout ``E[p]``.

    The only objective, because the sigmoid heads are the only readouts.

    There used to be a second one, ``nll`` -- negative log-likelihood of the
    target bucket -- which every head fitted before 2026-10-26 used, and it
    was the DEFAULT. It needed the head to define a distribution over the
    1001-point grid, and no head that still exists does: ScalarSigmoidHead and
    MLPSigmoidHead have no ``distribution``, no ``digits_of`` and no
    ``log_prob_of``, so ``nll`` could only ever raise. Keeping a crashing
    default around to document a retired alternative is worse than the
    documentation is worth.

    MSE is also the quantity the project reports and scores, so the fitting
    loss and the headline metric are now the same thing.
    """
    if objective != "mse":
        raise ValueError(
            f"unknown objective {objective!r}: 'mse' is the only one. 'nll' "
            "needed a distribution over the retired 1001-point grid."
        )
    p = head(feats).probability
    y = fit_target(bucket_targets).to(p.dtype)
    return ((p - y) ** 2).mean()
    raise ValueError(f"unknown objective {objective!r}")


def fit(head, feats, targets, *, epochs, lr, batch_size, val_frac, seed,
        weight_decay=0.0, objective="mse"):
    """Fit the head, keeping the epoch with the best validation loss.

    Keeping the LAST epoch was wrong in a way that matters more here than in
    ordinary training, because this head is **frozen** for the whole RL run
    (decision D25). A 4096 -> 1001 readout over ~7.5k cached vectors has far
    more parameters than examples, so the last epoch is where overfitting is
    worst -- and whatever it learned becomes a permanent handicap on the arm,
    not something later training can recover from.

    The val split is held out from the fit, so selecting on it is standard
    early stopping, not leakage into the training signal. It does make the
    reported val numbers mildly optimistic as an estimate of generalisation,
    which is why the chosen epoch and the train/val gap are both recorded.
    """
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(feats), generator=g)
    n_val = max(1, int(len(feats) * val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    best = {"epoch": -1, "val/loss": float("inf"), "state": None}
    for epoch in range(epochs):
        head.train()
        order = train_idx[torch.randperm(len(train_idx), generator=g)]
        total, n = 0.0, 0
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            opt.zero_grad()
            loss = head_loss(head, feats[idx], targets[idx], objective)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
            n += len(idx)
        head.eval()
        with torch.no_grad():
            v = head_loss(head, feats[val_idx], targets[val_idx], objective)
            out = head(feats[val_idx])
            err = (out.probability
                   - fit_target(targets[val_idx]).to(out.probability.dtype)).abs()
        history.append({"epoch": epoch, "train/loss": total / max(1, n),
                        "val/loss": float(v), "val/mean_abs_p_error": float(err.mean()),
                        # RMS, because the error distribution has a heavy tail:
                        # measured 0.0699 RMS against 0.0318 mean, i.e. ~5% of
                        # rows off by more than 0.1 carry most of the damage.
                        # Brier impact goes as E[e^2], so RMS is the honest
                        # summary and the mean understates it by 2.2x.
                        "val/rms_p_error": float((err ** 2).mean().sqrt()),
                        "val/max_abs_p_error": float(err.max())})
        improved = float(v) < best["val/loss"]
        if improved:
            best = {"epoch": epoch, "val/loss": float(v),
                    "state": {k: t.detach().clone()
                              for k, t in head.state_dict().items()}}
        print(f"  epoch {epoch:>3}  train {total / max(1, n):>8.4f}  "
              f"val {float(v):>8.4f}  mean|dp| {float(err.mean()):.5f}  "
              f"max|dp| {float(err.max()):.5f}"
              f"{'  <- best' if improved else ''}", flush=True)

    if best["state"] is not None and best["epoch"] != epochs - 1:
        head.load_state_dict(best["state"])
        last = history[-1]
        print(f"  restored epoch {best['epoch']} (val {best['val/loss']:.4f}); "
              f"the last epoch was {last['val/loss']:.4f}, and this head is "
              "frozen for the whole RL run")
    return history, val_idx, best["epoch"]


def fit_ridge(head, feats, targets, groups, *, val_frac, seed):
    """Ridge over a PCA basis -- heads.refit_ridge -- instead of Adam.

    THE REGIME IS n << p. ~220 examples per gold fold against a 4,096-wide
    (Qwen3-8B) or 5,120-wide (Qwen3.8) hidden state: Adam on that interpolates
    and stops early on noise, which is what the canary showed (val bouncing
    0.0508 -> 0.0572 between consecutive epochs). refit_ridge was written for
    exactly this -- "n < p permanently and 'fit to convergence' means
    interpolate" -- and selects its penalty and rank on an inner holdout.

    HELD OUT BY CLUSTER for the reported error, when groups are given: two
    rows of one cluster are the same market, so a row split would score the
    head partly on rows it effectively trained on. The saved head is then
    refitted on EVERY row at the solver's own selection.

    Returns ``(history, val_idx, best_epoch)`` shaped like fit()'s so the
    reporting and the gate below are shared.
    """
    y = target_probability(targets).float()
    g = torch.Generator().manual_seed(seed)
    n = len(feats)
    if groups:
        uniq = sorted(set(groups))
        order = torch.randperm(len(uniq), generator=g).tolist()
        held = {uniq[i] for i in order[:max(1, int(round(val_frac * len(uniq))))]}
        val_idx = torch.tensor([i for i, c in enumerate(groups) if c in held])
        gid = {c: i for i, c in enumerate(uniq)}
        gt = torch.tensor([gid[c] for c in groups])
    else:
        val_idx = torch.randperm(n, generator=g)[:max(1, int(n * val_frac))]
        gt = None
    tr = torch.ones(n, dtype=torch.bool)
    tr[val_idx] = False
    info = head.refit_ridge(feats[tr], y[tr],
                            groups=None if gt is None else gt[tr],
                            generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        p = head(feats[val_idx]).probability.reshape(-1).double()
    yv = fit_target(targets[val_idx])
    err = (p - yv).abs()
    hist = [{"epoch": 0, "train/loss": float("nan"),
             "val/loss": float((err ** 2).mean()),
             "val/mean_abs_p_error": float(err.mean()),
             "val/rms_p_error": float((err ** 2).mean().sqrt()),
             "val/max_abs_p_error": float(err.max()),
             "solver": "ridge", "lambda": info.get("lambda"),
             "rank": info.get("rank")}]
    print(f"  ridge: lambda {info.get('lambda')} rank {info.get('rank')} | "
          f"held-out ({'cluster' if gt is not None else 'row'} split, "
          f"{len(val_idx)} rows) MSE {hist[0]['val/loss']:.5f} "
          f"mean|dp| {hist[0]['val/mean_abs_p_error']:.5f}")
    # the SAVED head: refitted on every row
    head.refit_ridge(feats, y, groups=gt,
                     generator=torch.Generator().manual_seed(seed))
    return hist, val_idx, 0


def _refresh_surgery_metadata(model_dir, out, head, args) -> None:
    """Point prob_token_metadata.json at what prob_head.pt now actually IS.

    The surgery-time record is kept under ``surgery_head`` rather than
    discarded: it is the provenance of the embedding row and the token id, and
    only the readout was refitted. What changes is ``head``, which is the
    block a reader uses to answer "what architecture is this arm running".
    """
    meta_path = pathlib.Path(model_dir) / "prob_token_metadata.json"
    if not meta_path.exists():
        return
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError) as exc:
        print(f"  could not refresh {meta_path.name}: {exc}")
        return
    previous = meta.get("head")
    # Only claim the slot the metadata itself points at. A head saved under
    # --out some_other_name.pt is an ALTERNATIVE readout, and overwriting the
    # default's record with it would be the same lie in the other direction.
    pointed_at = (previous or {}).get("path", "prob_head.pt")
    if pathlib.Path(out).name != pointed_at:
        return
    if previous is not None and "surgery_head" not in meta:
        meta["surgery_head"] = previous
    meta["head"] = {
        "type": args.variant,
        "class": type(head).__name__,
        "objective": args.objective,
        "hidden_size": int(getattr(head, "hidden_size", 0)) or None,
        "parameters": int(sum(q.numel() for q in head.parameters())),
        "path": pathlib.Path(out).name,
        "fitted": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  refreshed {meta_path.name}: head -> {args.variant} "
          f"({meta['head']['parameters']} params)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, help="the warm-started marker arm")
    p.add_argument("--examples", required=True, help="warmstart_prob_marker.jsonl")
    p.add_argument("--variant", default="scalar_sigmoid",
                   help="head variant to fit: scalar_sigmoid or "
                        "mlp_sigmoid_w<WIDTH>. The grid and per-digit "
                        "readouts (bucket, fourier, bittoken, fixed_point, "
                        "random_code, digits_b<B>_d<N>, fourier_series) are "
                        "retired, and build_from_spec raises on them by "
                        "name -- not listed as argparse choices because "
                        "mlp_sigmoid_w<N> is a pattern, not a fixed set.")
    p.add_argument("--objective", default="mse", choices=("mse",),
                   help="squared error on E[p], the quantity actually "
                        "reported. The only objective: the retired 'nll' "
                        "needed a distribution over the 1001-point grid and "
                        "no surviving head has one.")
    p.add_argument("--out", default=None, help="defaults to <model-dir>/prob_head.pt")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--fit-batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--keep-dither", action="store_true",
                   help="Fit to the DITHERED target_bucket instead of "
                        "original_probability. The dither is applied after the "
                        "model has spoken, so no hidden state can predict it: "
                        "keeping it adds an irreducible 0.01 to the expected-p "
                        "error, which is 10x the warm-start gate. Only for "
                        "reproducing the pre-2026-10-05 fits.")
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="L2 on the head. Default 0 keeps the fit as it was; "
                        "worth raising if the train/val gap is large, since "
                        "the head is frozen for all of RL.")
    p.add_argument("--max-len", type=int, default=12288)
    p.add_argument("--seed", type=int, default=0)
    # AUTO = ridge in the chat format (the gold pipeline), adam otherwise so
    # every older caller is unchanged. Measured on the Qwen3-8B fold-0 SFT
    # model over TEN identical cluster splits: ridge held-out MSE 0.0193
    # (+66% vs a constant head) against adam's 0.0479 (+16%), ridge better on
    # 10/10. ~220 examples against a 4,096-wide state is n << p, and adam
    # there interpolates and early-stops on noise.
    p.add_argument("--solver", choices=("auto", "adam", "ridge"), default="auto",
                   help="ridge: heads.refit_ridge over a PCA basis, the "
                        "solver built for n << p; adam: the original "
                        "epoch loop; auto: ridge with --chat-format, else adam")
    p.add_argument("--chat-format", action="store_true",
                   help="rows are {prompt (raw), response} from "
                        "make_gold_fold_data.py; build each sequence with "
                        "prob_token.sft_dataset.encode, so the head is fitted "
                        "on exactly the sequence the SFT trained on")
    p.add_argument("--features-cache", default=None,
                   help="save/reuse extracted features, so refitting a different "
                        "head variant costs seconds instead of a GPU hour")
    p.add_argument("--targets-from", default=None,
                   help="fit to the targets in THIS file (same chains as "
                        "--examples, one for one); with --features-cache the "
                        "hidden states are reused, so a second target costs no GPU")
    p.add_argument("--brier-tolerance", type=float, default=1e-3)
    p.add_argument("--gate", choices=("fail", "warn"), default="fail",
                   help="'fail' exits non-zero when the head cannot reproduce "
                        "the baseline's forecasts; 'warn' reports and exits 0. "
                        "The pipeline passes warn: the gate was unreachable by "
                        "construction (the dither alone is 10x the threshold) "
                        "and the project compares Brier AFTER RL, so starting "
                        "from identical forecasts is not required.")
    p.add_argument("--anchor-text", default=None,
                   help="Fit on the hidden state preceding this literal instead "
                        "of the marker. Use '</probability>' against a model "
                        "that still writes decimals, to ask whether the "
                        "PRE-SFT backbone encodes the value at all -- which is "
                        "the control for a disappointing fit.")
    args = p.parse_args(argv)


    model_dir = pathlib.Path(args.model_dir)
    rows = load_examples(pathlib.Path(args.examples), args.limit)
    print(f"{len(rows)} examples; fitting the '{args.variant}' head")

    cache = pathlib.Path(args.features_cache) if args.features_cache else None
    group_ids: list = []
    kept_idx: list = []
    want_key = features_key(args, model_dir, pathlib.Path(args.examples))
    cached = None
    if cache and cache.is_file():
        blob = torch.load(cache, weights_only=True)
        have_key = blob.get("key")
        if have_key == want_key:
            cached = blob
        else:
            # Re-extract rather than fail: the features are reproducible, so a
            # mismatch costs a GPU hour, while using them costs the experiment.
            print(f"  IGNORING {cache}: it was extracted from different inputs")
            for field in sorted(set(want_key) | set(have_key or {})):
                was = (have_key or {}).get(field, "<absent>")
                now = want_key[field]
                if was != now:
                    print(f"    {field}: cached {was!r} != now {now!r}")
    if cached is not None:
        blob = cached
        feats, targets, skipped = blob["feats"], blob["targets"], blob.get("skipped", 0)
        # the cluster ids travel with the features, or a cached ridge fit
        # would fall back to a ROW split without saying so
        group_ids = list(blob.get("groups") or [])
        kept_idx = list(blob.get("kept") or [])
        hidden_size = feats.shape[1]
        print(f"  reused cached features: {tuple(feats.shape)}")
    else:
        # AutoModel, NOT AutoModelForCausalLM. We want hidden states, and the
        # causal-LM wrapper computes logits for every position first:
        # batch 8 x ~5000 tokens x 151936 vocab x 2 bytes is a 12 GB tensor,
        # which is exactly how job 254794 died --
        #   OutOfMemoryError: Tried to allocate 12.09 GiB
        #   ... in lm_head(hidden_states[:, slice_indices, :])
        # The backbone returns last_hidden_state, already post-final-norm,
        # which is the tensor the head is trained against anyway.
        from transformers import AutoModel, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        if args.anchor_text:
            # The anchor comes from the flag. Do NOT read the arm metadata: the
            # control fits against the BASELINE model, which has had no
            # vocabulary surgery and so has no prob_token_metadata.json.
            marker = args.anchor_text
        else:
            marker = json.loads(
                (model_dir / "prob_token_metadata.json").read_text()
            ).get("marker", "<|prob|>")
        if args.anchor_text:
            marker_ids = tokenizer.encode(marker, add_special_tokens=False)
            if len(marker_ids) != 1:
                # Use the LAST token of a multi-token anchor: the state that
                # predicts it is still the state just before the value's slot.
                print(f"  anchor {marker!r} is {len(marker_ids)} tokens; "
                      f"using its last ({marker_ids[-1]})")
                marker_ids = marker_ids[-1:]
        else:
            marker_ids = tokenizer.encode(marker, add_special_tokens=False)
            if len(marker_ids) != 1:
                raise SystemExit(f"{marker!r} is not atomic: {marker_ids}")
        model = AutoModel.from_pretrained(
            str(model_dir), dtype=torch.bfloat16).to(device).eval()
        # get_text_config(): gemma-4 and Qwen3.8 nest hidden_size under
        # text_config, and the top-level read raises on them.
        hidden_size = int(model.config.get_text_config().hidden_size)
        print(f"  extracting hidden states at the position predicting {marker!r}"
              f"{' (chat format)' if args.chat_format else ''}")
        if args.chat_format:
            feats, targets, skipped = extract_features_chat(
                model, tokenizer, rows, marker_ids[0], device,
                args.batch_size, args.max_len, undither=not args.keep_dither,
                groups=group_ids, kept=kept_idx)
        else:
            feats, targets, skipped = extract_features(
                model, tokenizer, rows, marker_ids[0], device,
                args.batch_size, args.max_len, undither=not args.keep_dither)
        del model
        torch.cuda.empty_cache()
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"feats": feats, "targets": targets, "skipped": skipped,
                        "groups": group_ids, "kept": kept_idx,
                        "key": want_key}, cache)
            print(f"  cached features -> {cache}")

    if args.targets_from:
        if not kept_idx:
            raise SystemExit("--targets-from needs the kept-row indices; this "
                             "cache predates them, or the rows are not chat format")
        targets = retarget(rows, load_examples(pathlib.Path(args.targets_from), args.limit),
                           kept_idx, undither=not args.keep_dither)
        print(f"  targets from {args.targets_from} ({len(targets)} rows)")
    print(f"  features {tuple(feats.shape)}, {skipped} examples skipped "
          f"(no marker in the tokenised text)")
    if skipped > 0.05 * len(rows):
        print(f"FATAL: {skipped}/{len(rows)} examples had no marker token. The "
              "SFT did not teach the format, so there is nothing to fit a head "
              "on.", file=sys.stderr)
        return 1

    n_buckets = 1001
    # "digits_b<B>_d<N>": the factorised readout both references actually use.
    # base 10 x 3 digits is FoNE-consistent, base 2 x 10 is BitTokens-consistent.
    # ONLY SIGMOID REGRESSORS. The classifier heads (digits_b<B>_d<D>, a
    # classifier per decimal digit; bucket, 1001-way over the grid) and the
    # fourier/beta/bittoken/encoder heads are gone -- see the note at the top
    # of src/prob_token/heads.py. build_from_spec is the ONE dispatch; this
    # site used to be a second one and the two disagreed, so a sigmoid head
    # could be fitted here and then fail to load for RL.
    from prob_token.heads import build_from_spec as _bfs

    head = _bfs({"variant": args.variant, "hidden_size": hidden_size})

    # The guard that used to live here -- refuse --objective nll for a
    # deterministic head, before a GPU was spent extracting features rather
    # than as an AttributeError partway through the first epoch -- is gone
    # with the objective it guarded. argparse now rejects anything but mse.
    objective = args.objective
    print(f"  objective: {objective}")

    torch.manual_seed(args.seed)
    if args.solver == "auto":
        args.solver = "ridge" if args.chat_format else "adam"
    print(f"  solver       {args.solver}")
    if args.solver == "ridge":
        history, val_idx, best_epoch = fit_ridge(
            head, feats, targets, group_ids or None,
            val_frac=args.val_frac, seed=args.seed)
    else:
        history, val_idx, best_epoch = fit(
            head, feats, targets, epochs=args.epochs, lr=args.lr,
            batch_size=args.fit_batch_size, val_frac=args.val_frac,
            seed=args.seed, weight_decay=args.weight_decay, objective=objective)
    # THE REFERENCE POINT, on the same held-out rows: a head that ignores the
    # hidden state and always answers the training mean. The Qwen3-8B fold-0
    # canary's Adam head scored val MSE 0.0508 against this baseline's 0.0595
    # -- 15% better than a constant -- and without the comparison on the line
    # 0.05 reads as a fit.
    _tr = torch.ones(len(feats), dtype=torch.bool)
    _tr[val_idx] = False
    _yt = fit_target(targets).float()
    _const = float(((_yt[val_idx] - _yt[_tr].mean()) ** 2).mean())
    print(f"  constant-mean head on the same held-out rows: MSE {_const:.5f}"
          f"  (fitted: {history[best_epoch]['val/loss']:.5f}, "
          f"{1 - history[best_epoch]['val/loss'] / _const:+.1%} vs constant)")

    # The BEST epoch, not the last: fit() restores the best epoch's weights, so
    # reporting history[-1] would describe a head that was not saved.
    final = history[best_epoch]
    mean_err = final["val/mean_abs_p_error"]
    rms_err = final.get("val/rms_p_error", mean_err)
    # Two different questions, and they differ by a lot here.
    #
    # The WORST CASE: a shift of d in p changes Brier by at most 2d. That is
    # the bound the original gate used, and it assumes every error pushes in
    # the harmful direction maximally -- which for a roughly unbiased readout
    # (measured bias +0.0006) it does not.
    #
    # The EXPECTED case: for error uncorrelated with (p - outcome), the Brier
    # increase is exactly E[e^2] = rms^2. Measured 0.0049, about 2.9% of the
    # baseline's 0.1697 on binary.
    brier_bound = 2 * mean_err
    brier_expected = rms_err ** 2
    print(f"\n  held-out mean |p - target| = {mean_err:.5f}  (rms {rms_err:.5f})")
    print(f"    Brier worst case  <= {brier_bound:.5f}  (2 * mean, assumes every "
          "error is maximally harmful)")
    print(f"    Brier expected     = {brier_expected:.5f}  (rms^2, for unbiased "
          "error)")
    passed = brier_bound <= args.brier_tolerance
    print(f"  warm-start gate ({args.brier_tolerance}): "
          f"{'PASS' if passed else 'FAIL'}  [{args.gate}]")
    if not passed:
        print("  The head does not reproduce the baseline's forecasts to within "
              "the gate. Note the gate is ADVISORY by default: the project's "
              "priority is marker USAGE, and the Brier comparison is made after "
              "RL, so the arms need not start from identical forecasts. The "
              "blocking gate is channel usage (slurm_binary_check.sh).")

    out = pathlib.Path(args.out) if args.out else model_dir / "prob_head.pt"
    # Save a SPEC beside the weights, so the checkpoint says how to rebuild
    # itself. Without it the loader has to guess from state-dict keys or trust
    # prob_token_metadata.json -- which records the head type at SURGERY time
    # and still said "bucket" for a model carrying a fitted fourier
    # EncoderSimilarityHead. A wrong reconstruction here would load silently
    # and return meaningless probabilities.
    torch.save({
        "head": head.state_dict(),
        "spec": {
            "variant": args.variant,
            "objective": args.objective,
            "hidden_size": int(hidden_size),
            "n_buckets": int(n_buckets),
            "anchor_text": args.anchor_text,
            "class": type(head).__name__,
            "temperature": float(getattr(head, "temperature", 0.0)) or None,
        },
    }, out)
    # And keep prob_token_metadata.json HONEST about the file this just
    # overwrote. The spec above fixed the loader, which is why no run was ever
    # actually misconfigured -- but the stale json was left to mislead human
    # and agent readers, and on 2026-10-27 it did exactly that: it still said
    # `type: bucket, n_buckets: 1001, parameters: 4109289, path: prob_head.pt`
    # for a warm start whose prob_head.pt had been a 131,102-parameter
    # FactorizedDigitHead since the day before. I read it, overrode a correct
    # "digit arm" label with "bucket arm", and reported two RL arms as running
    # an architecture that is not in this project anywhere.
    _refresh_surgery_metadata(model_dir, out, head, args)
    (out.with_suffix(".fit.json")).write_text(json.dumps({
        "variant": args.variant,
        # The .fit.json is the record a later reader uses to decide whether two
        # heads are comparable, so the OBJECTIVE belongs here and not only in
        # the head payload above. It was added to the payload dict alone, and
        # the first two mse fits (287614/287615) wrote `objective: null` -- the
        # precise failure the key exists to prevent, since mse and nll produce
        # heads that must never be compared with each other.
        "objective": args.objective,
        "examples": len(rows),
        "skipped": skipped,
        "hidden_size": hidden_size,
        "n_buckets": n_buckets,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "fitted_to": "target_bucket" if args.keep_dither else "original_probability",
        "weight_decay": args.weight_decay,
        "lr": args.lr,
        "seed": args.seed,
        "history": history,
        "final": final,
        "brier_upper_bound": brier_bound,
        "brier_expected": brier_expected,
        "gate_passed": passed,
        "gate_mode": args.gate,
    }, indent=2))
    print(f"  wrote {out}")
    if passed or args.gate == "warn":
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
