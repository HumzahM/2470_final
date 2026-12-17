"""Marker-arm readout for GRPO on VeRL 0.9.1.

The marker arm's probability is not in its text. It is a fitted head applied
to the hidden state that PREDICTS the last ``<|prob|>`` the completion emits
-- the position fit_prob_head fits on and infer_readout reads at eval. The
reward has to be computed from that value, so it can only exist after a
forward pass over the sampled sequence, and VeRL 0.9.1 computes its reward
BEFORE any such pass (inside the agent loop). This module closes that gap in
two patches, both installed by importing it (``actor_rollout_ref.model.
external_lib=prob_token.verl09_marker``, which HFModelConfig imports in the
trainer process AND in every worker) and both inert unless
``PT_MARKER_READOUT=1``:

WORKER. ``FSDPEngineWithLMHead.prepare_model_outputs`` gains a ``prob_head``
output: the head applied at EVERY position of the actor's old-log-prob pass,
in exactly ``log_probs``' layout. The trainer's ``response_from_nested`` then
maps response token t to the value at the position before it -- for the
marker token, the state that predicts it. Nothing is paired by hand, so
nothing can be mispaired. The pass is identified by ``calculate_entropy``
under no_grad: the reference model's pass sets it False and loads the SAME
directory (head file included), so without that test its values would
overwrite the actor's.

DRIVER. ``PPOTrainer._compute_old_log_prob`` (verl.trainer.ppo.v1.trainer_base) is followed by a rewrite of
``rm_scores``: -KL(p_after || head p) with gold_reward's clamp, or the prior's
KL minus the format penalty when the completion has no marker -- exactly the
eval's rule (an unreadable answer scores as the prior). The text reward the
agent loop computed is discarded for this arm.

THE HEAD IS FROZEN: the SFT fold's ridge head, copied into the RL output so
the eval reads the same function the reward did. GRPO trains the backbone to
produce states this readout decodes well; it does not move the readout.
"""

from __future__ import annotations

import os

ENV = "PT_MARKER_READOUT"
MARKER = "<|prob|>"


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def _f(name: str, default: float) -> float:
    v = os.environ.get(name, "")
    return float(v) if v.strip() else default


def pathwise_coef() -> float:
    """lambda on KL(p_after || head(h)) in the actor loss (pt_rl_signals)."""
    return _f("PT_PATHWISE_COEF", 0.0)


def sft_pathwise_on() -> bool:
    """PT_SFT_PATHWISE=1: the pathwise term inside VeRL's SFT trainer.

    sft_loss plus PT_PATHWISE_COEF * KL(target || head(h)) at the state that
    predicts <|prob|>, token-normalised like the RL's PT_PATHWISE_NORM=token
    (the marker counts as one trained token). The head is FROZEN (PROB_HEAD_FILE,
    read at its own layer); only the backbone learns to make it right. Targets
    come from the dataset (sft_dataset head_target_row, data.pt_head_target)."""
    return os.environ.get("PT_SFT_PATHWISE", "0") == "1"


def pg_coef() -> float:
    """Scale on VeRL's whole ppo loss (policy gradient + reference KL)."""
    return _f("PT_PG_COEF", 1.0)


def pathwise_norm() -> str:
    """PT_PATHWISE_NORM: 'seq' (default; the marker weighs one sequence) or
    'token' (one response token in the policy loss's token-mean -- the weight
    a written answer token of the text arm gets)."""
    v = os.environ.get("PT_PATHWISE_NORM", "seq").strip() or "seq"
    if v not in ("seq", "token"):
        raise RuntimeError(f"PT_PATHWISE_NORM must be seq or token, got {v!r}")
    return v


def pathwise_center() -> bool:
    """PT_PATHWISE_CENTER=1: centre the pathwise residual over the batch.

    d CE(y, p) / d logit = p - y. Every row's state is pushed along the SAME
    head direction, so the batch-mean residual is one coherent shift -- the
    lockstep that at 10x/30x the token weight threw head_p to 0.86/0.95 in one
    update (343043-4). The refit's intercept owns that mean; the backbone
    gets only p_i - y_i - mean(p - y), as GRPO's advantages are centred.
    Done on the driver by shifting the target: y' = y + mean(p_pre - y)."""
    return os.environ.get("PT_PATHWISE_CENTER", "0") == "1"


def head_pg_coef() -> float:
    """PT_HEAD_PG: weight of the SAMPLED-head policy-gradient term (0 = off).

    The text arm's number is sampled from the policy and GRPO raises the
    log-probability of numbers that beat their group. Here the marker's
    number is made the same kind of action: z ~ N(mu(h), sigma^2) in logit
    space, mu(h) the refit head as it stood before the step's rows, p =
    sigmoid(z) is what the reward scores, and the actor loss gains the PPO
    clipped surrogate on log N(z; mu_theta(h), sigma^2) with the row's own
    GRPO advantage -- weighed as ONE response token of the token-mean, as an
    answer token of the text arm is. The head's weights take no gradient (the
    refit owns them); the backbone does, through mu_theta(h). At eval the
    mean is read, no sampling."""
    return _f("PT_HEAD_PG", 0.0)


def head_sigma() -> float:
    """PT_HEAD_SIGMA: the sampled head's spread in logit units."""
    v = _f("PT_HEAD_SIGMA", 0.5)
    if not v > 0:
        raise RuntimeError(f"PT_HEAD_SIGMA must be > 0, got {v}")
    return v


def head_clip() -> float:
    """PT_HEAD_CLIP: the PPO ratio clip on the sampled head's term."""
    return _f("PT_HEAD_CLIP", 0.2)


def head_pg_center() -> bool:
    """PT_HEAD_PG_CENTER=1: centre the sampled head's per-row push over the batch.

    On policy the term's gradient on row i's logit is c_i = -A_i (z_i - mu_i)
    / sigma^2, and every row's state moves along the SAME head direction, so
    sum_i c_i is one coherent shift of every readout -- with sampling noise a
    random one, a new sign each step (344149-51: head_p 0.50 -> 0.80 -> 0.15
    at weight 1, as at 16: Adam divides the scale out). The refit's intercept
    owns that mean; the backbone gets c_i - mean(c), as the centred pathwise
    term did. The driver computes c with GRPO's own advantage (group mean and
    std over uid), and the actor's loss is then the linear surrogate
    sum_i (c_i - c_bar) mu_theta_i, one token's weight per marker."""
    return os.environ.get("PT_HEAD_PG_CENTER", "0") == "1"


def grpo_advantage(scores, groups, eps: float = 1e-6):
    """VeRL's GRPO outcome advantage: (r - group mean) / (group std + eps),
    std unbiased; a group of one gets mean 0, std 1."""
    import statistics as st
    by: dict = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    out = [0.0] * len(scores)
    for rows in by.values():
        v = [float(scores[i]) for i in rows]
        if len(v) > 1:
            m, sd = st.mean(v), st.stdev(v)
        else:
            m, sd = 0.0, 1.0
        for i in rows:
            out[i] = (float(scores[i]) - m) / (sd + eps)
    return out


def _grad_head_on() -> bool:
    """The update forward must read the head with gradient into the backbone."""
    return pathwise_coef() > 0 or head_pg_coef() > 0


def refit_on() -> bool:
    """PT_REFIT=1: re-solve the head every step on the current weights' states
    (prob_token.pt_refit). The reward and the published head use the refit."""
    return os.environ.get("PT_REFIT", "0") == "1"


def force_marker_on() -> bool:
    """PT_FORCE_MARKER=1: every rollout ends at <|prob|> (rollout patch)."""
    return os.environ.get("PT_FORCE_MARKER", "0") == "1"


def dense_beta() -> float:
    """beta on the per-segment probe credit (adv_estimator=pt_grpo_dense)."""
    return _f("PT_DENSE_BETA", 0.0)


# ----------------------------------------------------------------- pure parts

def last_marker_index(response_ids, marker_id: int):
    """Index of the last marker in one response, or None."""
    import torch
    hits = (torch.as_tensor(response_ids) == marker_id).nonzero(as_tuple=True)[0]
    return int(hits[-1]) if hits.numel() else None


def marker_score(head_p, p_after: float, p_before: float, brier: bool = False):
    """(score, kl, parsed) -- the text arm's rule (gold_reward.reward_of),
    scored on the head's number."""
    from prob_token.gold_reward import UNPARSED_PENALTY, gold_kl, reward_of
    if head_p is None:
        kl = gold_kl(p_after, p_before)
        return reward_of(p_after, p_before, brier) - UNPARSED_PENALTY, kl, 0.0
    kl = gold_kl(p_after, float(head_p))
    return reward_of(p_after, float(head_p), brier), kl, 1.0


def find_final_norm(module):
    """The text decoder's final norm: its output is last_hidden_state.

    ``language_model.norm`` when the model is a multimodal wrapper (gemma-4,
    Qwen3.5/3.8 ConditionalGeneration), else the shortest plain ``*.norm``
    outside the layers and any vision/audio tower -- whose merger norms are
    named ``...visual.merger.norm`` and are SHORTER than the text one.
    """
    skip = ("layers", "vision", "visual", "audio", "merger", "embed")
    cands = [(n, m) for n, m in module.named_modules()
             if n.split(".")[-1] == "norm" and not any(t in n for t in skip)]
    lm = [c for c in cands if "language_model" in c[0]]
    pool = lm or cands
    if not pool:
        raise RuntimeError("marker readout: no final norm module found")
    return min(pool, key=lambda c: len(c[0]))


def find_decoder_layers(module):
    """The text decoder's layer ModuleList (same naming rules as
    find_final_norm: prefer ``language_model``, skip vision/audio towers)."""
    import torch
    skip = ("vision", "visual", "audio", "merger", "embed")
    cands = [(n, m) for n, m in module.named_modules()
             if n.split(".")[-1] == "layers" and isinstance(m, torch.nn.ModuleList)
             and not any(t in n for t in skip)]
    lm = [c for c in cands if "language_model" in c[0]]
    pool = lm or cands
    if not pool:
        raise RuntimeError("layer readout: no decoder layers found")
    return min(pool, key=lambda c: len(c[0]))


def readout_module(module, layer):
    """(name, module) whose forward output is the state the head reads:
    the final norm for a final-norm head (layer None or the last), else
    decoder layer ``layer`` (hidden_states numbering, 1-based)."""
    if layer is not None:
        lname, layers = find_decoder_layers(module)
        n = len(layers)
        if not 1 <= layer <= n:
            raise RuntimeError(f"head layer {layer} outside 1..{n}")
        if layer < n:
            return f"{lname}.{layer - 1}", layers[layer - 1]
    return find_final_norm(module)


# ----------------------------------------------------------------- worker side

def _at_marker(head) -> bool:
    """The head reads the state AT the marker (spec read_at "marker")."""
    return getattr(head, "read_at", "before") == "marker"


def _to_token_layout(v, cu, at_marker: bool):
    """Per-position head values -> the trainer's per-token layout.

    The trainer maps response token t to the value at position t-1 (as for
    log_probs), so a head that reads the state PREDICTING the marker needs
    nothing. A head that reads the state AT the marker needs its values
    moved back one place within each sequence: position j carries head(h[j+1]),
    which the trainer then hands to token j+1. A sequence's last position has
    no successor and keeps its own value (no token is ever paired with it).
    v: (total_valid,) flat in input order; cu: (B+1,) offsets. Differentiable."""
    import torch
    if not at_marker:
        return v
    n = v.shape[0]
    idx = torch.arange(n, device=v.device) + 1
    last = (cu[1:] - 1).to(v.device)
    idx[last] = last
    return v[idx]


def _load_head(local_path: str, device):
    from pathlib import Path

    from prob_token.infer_readout import load_head
    path = Path(local_path) / os.environ.get("PROB_HEAD_FILE", "prob_head.pt")
    if not path.is_file():
        raise RuntimeError(f"marker readout: no {path.name} in {local_path}; "
                           "the marker arm cannot be rewarded without its head")
    head, spec = load_head(path)
    return head.to(device), spec


def _patch_engine():
    import torch
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp import transformer_impl as ti

    cls = ti.FSDPEngineWithLMHead
    if getattr(cls, "_pt_marker_patched", False):
        return
    orig = cls.prepare_model_outputs

    def _ensure(self):
        if getattr(self, "_pt_head", None) is not None:
            return
        dev = next(self.module.parameters()).device
        self._pt_head, _ = _load_head(self.model_config.local_path, dev)
        self._pt_head.eval()
        for q in self._pt_head.parameters():
            q.requires_grad_(False)          # never stepped: the backbone learns, not the head
        # the head's own depth (spec["layer"]); the final norm otherwise
        name, norm = readout_module(self.module, getattr(self._pt_head, "read_layer", None))
        self._pt_hidden = None

        def hook(_m, _inp, out):
            if isinstance(out, tuple):          # a decoder layer: (hidden, ...)
                out = out[0]
            if not torch.is_grad_enabled():
                self._pt_hidden = out.detach()
            elif _grad_head_on():
                self._pt_hidden_grad = out      # attached: pathwise / sampled head
        norm.register_forward_hook(hook)
        print(f"[marker readout] head attached; hidden from {name}, read "
              f"{'AT the marker' if _at_marker(self._pt_head) else 'before the marker'}", flush=True)

    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        model_output = orig(self, output, output_args, micro_batch, logits_processor_func)
        if torch.is_grad_enabled():
            hidden = getattr(self, "_pt_hidden_grad", None)
            self._pt_hidden_grad = None
            if _grad_head_on():
                if hidden is None:
                    raise RuntimeError("pathwise: the readout hook captured nothing")
                cu = micro_batch["input_ids"].offsets()
                lens = cu.diff()
                mask = (torch.arange(hidden.shape[1], device=hidden.device)
                        < lens.to(hidden.device).unsqueeze(1))
                head = _pathwise_head(self)
                dtype = next(head.parameters()).dtype
                hv = hidden[mask].to(dtype)
                if pathwise_coef() > 0:
                    p = head(hv, sample=False).probability.reshape(-1).float()
                    p = _to_token_layout(p, cu, _at_marker(self._pt_head))
                    model_output["pt_head_p"] = torch.nested.nested_tensor_from_jagged(p, cu.to(p.device))
                if head_pg_coef() > 0:
                    lg = _to_token_layout(head.logits(hv).reshape(-1).float(), cu, _at_marker(self._pt_head))
                    model_output["pt_head_logit"] = torch.nested.nested_tensor_from_jagged(lg, cu.to(lg.device))
            return model_output
        want = tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False)
        if not want:
            return model_output
        if tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True):
            raise RuntimeError("marker readout supports use_remove_padding=False only")
        hidden = self._pt_hidden
        self._pt_hidden = None
        if hidden is None:
            raise RuntimeError("marker readout: the readout hook captured nothing")
        cu = micro_batch["input_ids"].offsets()
        lens = cu.diff()
        mask = torch.arange(hidden.shape[1], device=hidden.device) < lens.to(hidden.device).unsqueeze(1)
        h = hidden[mask]                       # (total_valid, H), log_probs' order
        dtype = next(self._pt_head.parameters()).dtype
        with torch.no_grad():
            p = self._pt_head(h.to(dtype), sample=False).probability.reshape(-1).float()
        p = _to_token_layout(p, cu, _at_marker(self._pt_head))
        model_output["prob_head"] = torch.nested.nested_tensor_from_jagged(p, cu.to(p.device))
        if dense_beta() > 0:
            if _at_marker(self._pt_head):
                raise RuntimeError("PT_DENSE_BETA probes read the state before the marker; "
                                   "not supported for a head that reads AT it")
            model_output["pt_probe"] = _teacher_forced_probes(self, micro_batch)
        if refit_on():
            model_output["pt_feat"] = _marker_features(self, micro_batch, h, cu)
        return model_output

    def _wrapped(self, *a, **k):
        _ensure(self)
        return prepare_model_outputs(self, *a, **k)

    cls.prepare_model_outputs = _wrapped
    # The hook must exist BEFORE the first forward of the pass it reads, and
    # prepare_model_outputs runs after the forward -- so attach on the first
    # forward_step instead, and let the wrapper above re-check.
    orig_fs = cls.forward_step

    def forward_step(self, micro_batch, loss_function, forward_only):
        _ensure(self)
        # a checkpointed decoder layer re-fires the hook in backward's
        # recompute; never let that stale capture outlive its step
        self._pt_hidden_grad = None
        lam, pg = pathwise_coef(), pg_coef()
        if forward_only or loss_function is None or (lam <= 0 and pg == 1.0 and head_pg_coef() <= 0):
            return orig_fs(self, micro_batch, loss_function, forward_only)
        return orig_fs(self, micro_batch, _with_pathwise(loss_function, lam, pg), forward_only)

    cls.forward_step = forward_step
    cls._pt_marker_patched = True


def _marker_features(engine, micro_batch, h, cu):
    """Per sample, the (H,) state the head reads for the response's LAST
    <|prob|>: the one predicting it, or the one AT it for a read_at "marker"
    head (NaN if the response has none). The prompt itself names the marker,
    so only response positions count. h: (total_valid, H) in input order."""
    import torch

    from prob_token.infer_readout import marker_id as _marker_id
    if getattr(engine, "_pt_mid_feat", None) is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(engine.model_config.local_path)
        engine._pt_mid_feat = _marker_id(tok, MARKER)
    if "prompts" not in micro_batch.keys() or not micro_batch["prompts"].is_nested:
        raise RuntimeError("refit needs nested prompts in the micro-batch")
    plens = micro_batch["prompts"].offsets().diff().tolist()
    seqs = micro_batch["input_ids"].unbind()
    rows = []
    back = 0 if _at_marker(engine._pt_head) else 1
    for i, seq in enumerate(seqs):
        P = int(plens[i])
        hits = (seq[P:] == engine._pt_mid_feat).nonzero(as_tuple=True)[0]
        if hits.numel() and P + int(hits[-1]) >= 1:
            rows.append(h[int(cu[i]) + P + int(hits[-1]) - back].float())
        else:
            rows.append(torch.full((h.shape[1],), float("nan"), device=h.device))
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged)


#: Appended at each probe point; the head reads the state after it, which is
#: the state that predicts <|prob|> in the answer format it was fit on.
PROBE_SUFFIX = "<probability>"


def _teacher_forced_probes(engine, micro_batch):
    """The head read as it was fit: "<probability>" appended after each step.

    For every segment start s of each response (pt_rl_signals.segment_starts:
    0, then the token after each newline, up to the last marker), the suffix
    is appended after response token s-1 and the head read at the suffix's
    last state. All suffixes go into ONE extra forward per micro-batch with a
    4D mask: each suffix sees the sequence up to its anchor and itself, the
    original tokens see only themselves (plain causal), so the extra rows
    change nothing else. One forward per micro-batch on every rank keeps
    FSDP's collectives aligned. Output: per-position values in prob_head's
    layout, NaN except at the anchors (anchor P+s-1 <-> response token s).
    """
    import torch
    from transformers import AutoTokenizer

    from prob_token import pt_rl_signals as sig
    from prob_token.infer_readout import marker_id as _marker_id

    if getattr(engine, "_pt_tok", None) is None:
        engine._pt_tok = AutoTokenizer.from_pretrained(engine.model_config.local_path)
        engine._pt_suffix = engine._pt_tok(PROBE_SUFFIX, add_special_tokens=False)["input_ids"]
        engine._pt_bounds = sig.boundary_ids(engine._pt_tok)
        engine._pt_mid = _marker_id(engine._pt_tok, MARKER)
    if "prompts" not in micro_batch.keys() or not micro_batch["prompts"].is_nested:
        raise RuntimeError("dense probes need nested prompts in the micro-batch")
    ids_nt = micro_batch["input_ids"]
    cu = ids_nt.offsets()
    plens = micro_batch["prompts"].offsets().diff().tolist()
    seqs = ids_nt.unbind()
    dev = seqs[0].device
    suf = torch.tensor(engine._pt_suffix, device=dev)
    m = suf.numel()
    out = torch.full((int(cu[-1]),), float("nan"), device=dev)
    exts, poss, anchors_all, lens = [], [], [], []
    for i, seq in enumerate(seqs):
        P, L = int(plens[i]), seq.numel()
        resp = seq[P:].tolist()
        hits = [t for t, x in enumerate(resp) if x == engine._pt_mid]
        end = hits[-1] if hits else len(resp)
        starts = sig.segment_starts(resp, engine._pt_bounds, end)
        anchors = [P + st - 1 for st in starts]
        ext = torch.cat([seq] + [suf] * len(anchors))
        pos = torch.cat([torch.arange(L, device=dev)]
                        + [torch.arange(a + 1, a + 1 + m, device=dev) for a in anchors])
        exts.append(ext); poss.append(pos); anchors_all.append(anchors); lens.append(L)
    T = max(e.numel() for e in exts)
    B = len(exts)
    dtype = next(engine._pt_head.parameters()).dtype
    # BOOLEAN mask, True = may attend: SDPA accepts it whatever the query's
    # dtype is under autocast (an additive mask must match it exactly).
    ids = torch.zeros(B, T, dtype=exts[0].dtype, device=dev)
    pos = torch.zeros(B, T, dtype=torch.long, device=dev)
    mask = torch.zeros((B, 1, T, T), dtype=torch.bool, device=dev)
    for b in range(B):
        n, L = exts[b].numel(), lens[b]
        ids[b, :n], pos[b, :n] = exts[b], poss[b]
        mask[b, 0, :L, :L] = torch.ones(L, L, dtype=torch.bool, device=dev).tril()
        for k, a in enumerate(anchors_all[b]):
            r0 = L + k * m
            mask[b, 0, r0:r0 + m, : a + 1] = True
            mask[b, 0, r0:r0 + m, r0:r0 + m] = torch.ones(m, m, dtype=torch.bool, device=dev).tril()
        for r in range(n, T):                     # padding rows: attend to self only
            mask[b, 0, r, r] = True
    engine._pt_hidden = None
    engine.module(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    hidden = engine._pt_hidden
    engine._pt_hidden = None
    if hidden is None:
        raise RuntimeError("dense probes: the readout hook captured nothing")
    for b in range(B):
        L = lens[b]
        rows = torch.tensor([L + k * m + m - 1 for k in range(len(anchors_all[b]))], device=dev)
        with torch.no_grad():
            q = engine._pt_head(hidden[b, rows].to(dtype), sample=False).probability.reshape(-1).float()
        idx = torch.tensor(anchors_all[b], device=dev) + int(cu[b])
        out[idx] = q
    return torch.nested.nested_tensor_from_jagged(out, cu.to(dev))


def _pathwise_head(engine):
    """The head the pathwise term differentiates through.

    Without the refit: the frozen SFT head. With it: the refit as it stood
    before this step's rows (prob_head_pathwise_s{n}.pt, newest n, which the
    driver saves at the top of its refit step) -- fit on the buffer only, so
    this step's rows are out of its fit, as they are for the out-of-fold
    heads that set their reward. Its weights take no gradient; only the
    backbone does."""
    if not refit_on():
        return engine._pt_head
    import pathlib
    import re

    import torch
    d = pathlib.Path(os.environ["PT_REFIT_DIR"])
    best = None
    for f in d.glob("prob_head_pathwise_s*.pt"):
        m = re.fullmatch(r"prob_head_pathwise_s(\d+)\.pt", f.name)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), f)
    if best is None:
        raise RuntimeError(f"pathwise: no refit head in {d}; the driver's refit did not save one")
    if getattr(engine, "_pt_pw_step", None) != best[0]:
        import copy
        blob = torch.load(best[1], map_location="cpu", weights_only=False)
        h = copy.deepcopy(engine._pt_head)
        h.load_state_dict(blob["head"])
        for q in h.parameters():
            q.requires_grad_(False)
        engine._pt_pw_head = h.to(next(engine._pt_head.parameters()).device).eval()
        engine._pt_pw_step = best[0]
        print(f"[marker readout] pathwise reads pre-step refit head s{best[0]}", flush=True)
    return engine._pt_pw_head


def _sft_pathwise_loss(model_output, data):
    """The SFT head loss over a no-padding micro-batch: (loss, n, kl_sum).

    Head probabilities and targets are jagged over the WHOLE sequence; the
    target is rolled left by one, as sft_loss rolls loss_mask, so position
    t's head output (read from the state at t) meets the target of token
    t+1 -- the marker's target lands on the state that predicts it."""
    import torch

    from prob_token.pt_rl_signals import pathwise_loss_token
    if "pt_target" not in data.keys():
        raise RuntimeError("SFT pathwise: no pt_target in the batch; set data.pt_head_target")
    if "pt_head_p" not in model_output:
        raise RuntimeError("SFT pathwise: no pt_head_p from the forward")
    hp = model_output["pt_head_p"].values()
    tgt = data["pt_target"].values().to(hp.device, hp.dtype)
    if tgt.shape != hp.shape:
        raise RuntimeError(f"SFT pathwise: {tgt.shape[0]} targets for {hp.shape[0]} states")
    tgt = torch.roll(tgt, shifts=-1, dims=0)
    return pathwise_loss_token(hp.unsqueeze(0), tgt.unsqueeze(0),
                               data["dp_size"] or 1, data["batch_num_tokens"])


def _with_pathwise(loss_function, lam: float, pg: float):
    """pg * VeRL's loss + lam * KL(p_after || head(h)) at the marker."""
    def lf(model_output, data, dp_group=None):
        import torch
        from verl.utils.metric import AggregationType, Metric
        from verl.workers.utils.padding import no_padding_2_padding

        from prob_token.pt_rl_signals import pathwise_loss, pathwise_loss_token
        loss, metrics = loss_function(model_output=model_output, data=data, dp_group=dp_group)
        loss = loss * pg
        if lam > 0 and sft_pathwise_on():
            pl, n, kl_sum = _sft_pathwise_loss(model_output, data)
            loss = loss + lam * pl
            metrics["pathwise/loss"] = Metric(value=float(pl.detach()), aggregation=AggregationType.SUM)
            metrics["pathwise/kl_mean"] = Metric(value=kl_sum / max(n, 1), aggregation=AggregationType.MEAN)
            metrics["pathwise/n"] = Metric(value=float(n), aggregation=AggregationType.SUM)
        elif lam > 0:
            if "pt_target" not in data.keys():
                raise RuntimeError("pathwise: no pt_target in the actor's batch; the driver "
                                   "did not write it or VeRL did not forward it")
            if "pt_head_p" not in model_output:
                raise RuntimeError("pathwise: no pt_head_p from the update forward")
            hp = no_padding_2_padding(model_output["pt_head_p"], data)
            tgt = torch.zeros_like(hp)
            for i, row in enumerate(data["pt_target"].unbind()):
                n = min(row.shape[0], tgt.shape[1])
                tgt[i, :n] = row[:n].to(tgt.device, tgt.dtype)
            gbs = data["global_batch_size"] or hp.shape[0]
            dp = data["dp_size"] or 1
            if pathwise_norm() == "token":
                pl, n, kl_sum = pathwise_loss_token(hp, tgt, dp, data["batch_num_tokens"])
            else:
                pl, n, kl_sum = pathwise_loss(hp, tgt, dp, gbs)
            loss = loss + lam * pl
            metrics["pathwise/loss"] = Metric(value=float(pl.detach()), aggregation=AggregationType.SUM)
            metrics["pathwise/kl_mean"] = Metric(value=kl_sum / max(n, 1), aggregation=AggregationType.MEAN)
            metrics["pathwise/n"] = Metric(value=float(n), aggregation=AggregationType.SUM)
        cpg = head_pg_coef()
        if cpg > 0:
            from prob_token.pt_rl_signals import head_pg_loss
            need = ("pt_pg_c", "pt_pg_m") if head_pg_center() else ("pt_pg_z", "pt_pg_mu", "pt_pg_m")
            for k in need:
                if k not in data.keys():
                    raise RuntimeError(f"sampled head: no {k} in the actor's batch")
            if "pt_head_logit" not in model_output:
                raise RuntimeError("sampled head: no pt_head_logit from the update forward")
            mu_new = no_padding_2_padding(model_output["pt_head_logit"], data)

            def pad(key):
                t = torch.zeros_like(mu_new)
                for i, row in enumerate(data[key].unbind()):
                    n = min(row.shape[0], t.shape[1])
                    t[i, :n] = row[:n].to(t.device, t.dtype)
                return t
            m = pad("pt_pg_m") > 0
        if cpg > 0 and head_pg_center():
            from prob_token.pt_rl_signals import head_pg_loss_centered
            hl, st_ = head_pg_loss_centered(mu_new, pad("pt_pg_c"), m, data["dp_size"] or 1,
                                            data["batch_num_tokens"])
            loss = loss + cpg * hl
            metrics["headpg/loss"] = Metric(value=float(hl.detach()), aggregation=AggregationType.SUM)
            for k, v in st_.items():
                metrics[f"headpg/{k}"] = Metric(value=v, aggregation=AggregationType.MEAN)
        elif cpg > 0:
            z, mu_old = pad("pt_pg_z"), pad("pt_pg_mu")
            adv = torch.zeros(mu_new.shape[0], device=mu_new.device, dtype=mu_new.dtype)
            for i, (a_row, r_row) in enumerate(zip(data["advantages"].unbind(),
                                                   data["response_mask"].unbind())):
                sel = a_row[r_row.to(torch.bool)]
                if sel.numel():
                    adv[i] = sel[0].to(adv.dtype)       # GRPO outcome: one value per row
            hl, st_ = head_pg_loss(mu_new, mu_old, z, m, adv, head_sigma(), head_clip(),
                                   data["dp_size"] or 1, data["batch_num_tokens"])
            loss = loss + cpg * hl
            metrics["headpg/loss"] = Metric(value=float(hl.detach()), aggregation=AggregationType.SUM)
            for k, v in st_.items():
                metrics[f"headpg/{k}"] = Metric(value=v, aggregation=AggregationType.MEAN)
        return loss, metrics
    return lf




# ----------------------------------------------------------------- driver side

def rewrite_rewards(trainer, batch, metrics: dict) -> None:
    """Replace rm_scores with the head readout's reward. Driver process."""
    import math
    import statistics as st

    import torch
    import transfer_queue as tq
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.padding import response_from_nested

    from prob_token.infer_readout import marker_id as _marker_id

    mid = _marker_id(trainer.tokenizer, MARKER)
    fields = ["prob_head", "responses", "response_mask", "rm_scores", "extra_fields"]
    if dense_beta() > 0:
        fields.append("pt_probe")
    if refit_on():
        if dense_beta() > 0:
            raise RuntimeError("PT_REFIT reads its head on the driver; dense probes "
                               "still read the worker's frozen head")
        if _grad_head_on() and not os.environ.get("PT_REFIT_DIR"):
            raise RuntimeError("PT_REFIT + pathwise/sampled head needs PT_REFIT_DIR: the "
                               "actor reads the step's refit head from there")
        if not force_marker_on():
            raise RuntimeError("PT_REFIT needs PT_FORCE_MARKER=1: the rollout patch "
                               "carries each row's cluster_id for the refit's folds")
        fields += ["pt_feat", "uid"]
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                           select_fields=fields)
    if "prob_head" not in data.keys():
        raise RuntimeError("marker readout: no prob_head from the actor; the worker "
                           "patch did not run, and the text reward must not stand in")
    ph = response_from_nested(data["prob_head"], data["response_mask"]).unbind()
    tf = None
    if dense_beta() > 0:
        if "pt_probe" not in data.keys():
            raise RuntimeError("dense: no pt_probe from the actor; the teacher-forced "
                               "probe pass did not run")
        tf = response_from_nested(data["pt_probe"], data["response_mask"]).unbind()
    resp = data["responses"].unbind()
    old = data["rm_scores"].unbind()
    extra = list(data["extra_fields"])
    from prob_token import pt_rl_signals as sig
    lam, beta = pathwise_coef(), dense_beta()
    if beta > 0 and getattr(trainer, "_pt_bounds", None) is None:
        trainer._pt_bounds = sig.boundary_ids(trainer.tokenizer)
    if force_marker_on():
        kinds = [e.get("pt_forced") if isinstance(e, dict) else None for e in extra]
        if any(k is None for k in kinds):
            raise RuntimeError("PT_FORCE_MARKER=1 but a rollout carries no pt_forced: "
                               "the agent-loop patch did not run in the rollout workers")
        for k in ("tag", "budget", "own"):
            metrics[f"marker/forced_{k}"] = sum(x == k for x in kinds) / len(kinds)
    if head_pg_coef() > 0 and not refit_on():
        raise RuntimeError("PT_HEAD_PG needs PT_REFIT=1: the sampled head's mean is the "
                           "pre-step refit head, which the driver and actor share")
    refit_p = _refit_step(trainer, data, extra, metrics) if refit_on() else None
    cpg = head_pg_coef()
    if cpg > 0:
        mus = trainer._pt_pg_mu
        gen = torch.Generator().manual_seed(7919 * int(os.environ.get("PT_HEAD_SEED", "0") or 0)
                                            + trainer._pt_refit_n)
        sig_ = head_sigma()
        zs = [None if m_ is None else m_ + sig_ * float(torch.randn(1, generator=gen))
              for m_ in mus]
        pg_z, pg_mu, pg_m, pg_p, pg_mean = [], [], [], [], []
    rows, tgts, scores, kls, parsed, ps = [], [], [], [], [], []
    probe_last, probe_n, dabs = [], [], []
    for i in range(len(resp)):
        info = extra[i].get("reward_extra_info", {}) if isinstance(extra[i], dict) else {}
        if "p_after" not in info or "p_before" not in info:
            raise RuntimeError("marker readout: reward_extra_info lacks p_after/p_before")
        pa = float(info["p_after"])
        j = last_marker_index(resp[i], mid)
        hp = float(ph[i][j]) if j is not None else None
        if refit_p is not None:
            hp = refit_p[i] if j is not None else None
        if cpg > 0:
            n_r = old[i].shape[0]
            rz, rmu, rm = (torch.zeros(n_r, dtype=torch.float32) for _ in range(3))
            if j is not None and zs[i] is not None:
                # the reward scores the SAMPLED number, as the text arm's does
                from prob_token.pt_refit import LOGIT_CLAMP
                zc = min(max(zs[i], -LOGIT_CLAMP), LOGIT_CLAMP)
                hp = 1.0 / (1.0 + math.exp(-zc))
                rz[j], rmu[j], rm[j] = zs[i], mus[i], 1.0
                pg_p.append(hp); pg_mean.append(1.0 / (1.0 + math.exp(-mus[i])))
            elif j is not None:
                hp = None                       # no state, no number: scored as the prior
            pg_z.append(rz); pg_mu.append(rmu); pg_m.append(rm)
        s, kl, ok = marker_score(hp, pa, float(info["p_before"]),
                                 brier=float(info.get("brier", 0.0)) > 0)
        n_resp = old[i].shape[0]
        if beta > 0:
            end = j if j is not None else n_resp
            starts = sig.segment_starts(resp[i], trainer._pt_bounds, end)
            probes = [float(tf[i][t]) for t in starts]
            if any(math.isnan(x) for x in probes):
                raise RuntimeError("dense: a segment start has no teacher-forced probe "
                                   "(driver and worker disagree on the segments)")
            row = sig.dense_row(n_resp, starts, probes, s, pa)
            probe_n.append(len(starts))
            dabs.extend(abs(float(row[t])) for t in starts if t < n_resp - 1)
            if hp is not None and len(starts) > 1:
                probe_last.append((probes[-1], hp))
        else:
            row = torch.zeros_like(old[i], dtype=torch.float32)
            row[-1] = s
        rows.append(row)
        if lam > 0:
            shift = getattr(trainer, "_pt_pw_shift", 0.0) if pathwise_center() else 0.0
            tgts.append(sig.encode_target(n_resp, j, min(max(pa + shift, 0.0), 1.0)))
        scores.append(s); kls.append(kl); parsed.append(ok)
        if hp is not None:
            ps.append(hp)
    out = {"rm_scores": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}
    if lam > 0:
        out["pt_target"] = torch.nested.as_nested_tensor(tgts, layout=torch.jagged)
    if cpg > 0:
        fields_pg = (("pt_pg_z", pg_z), ("pt_pg_mu", pg_mu), ("pt_pg_m", pg_m))
        if head_pg_center():
            # c_i = -A_i (z_i - mu_i) / sigma^2 with GRPO's advantage, centred
            # over the rows that have a sample
            uids = [str(u) for u in data["uid"]] if "uid" in data.keys() else None
            if uids is None or len(uids) != len(scores):
                raise RuntimeError("sampled head (centred): no uid per row for GRPO's groups")
            adv = grpo_advantage(scores, uids)
            sig2 = head_sigma() ** 2
            idx = [i for i in range(len(pg_m)) if float(pg_m[i].sum()) > 0]
            c = {i: -adv[i] * (zs[i] - mus[i]) / sig2 for i in idx}
            cbar = sum(c.values()) / len(c) if c else 0.0
            pg_c = []
            for i in range(len(pg_m)):
                row = torch.zeros_like(pg_m[i])
                if i in c:
                    row[pg_m[i] > 0] = c[i] - cbar
                pg_c.append(row)
            fields_pg = (("pt_pg_c", pg_c), ("pt_pg_m", pg_m))
            metrics["headpg/c_bar"] = cbar
            metrics["headpg/c_abs"] = sum(abs(v - cbar) for v in c.values()) / max(len(c), 1)
        for k, v in fields_pg:
            out[k] = torch.nested.as_nested_tensor(v, layout=torch.jagged)
        metrics["headpg/sample_p_mean"] = st.mean(pg_p) if pg_p else float("nan")
        metrics["headpg/mean_p_mean"] = st.mean(pg_mean) if pg_mean else float("nan")
        metrics["headpg/n_rows"] = float(len(pg_p))
    tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id,
                    fields=tu.get_tensordict(out))
    if beta > 0:
        metrics["marker/probe_segments"] = st.mean(probe_n)
        metrics["marker/probe_credit_abs"] = st.mean(dabs) if dabs else 0.0
        if len(probe_last) > 2:
            a, b = zip(*probe_last)
            try:
                metrics["marker/probe_last_vs_head_corr"] = st.correlation(a, b)
            except st.StatisticsError:
                pass
    if lam > 0:
        metrics["pathwise/targets_per_batch"] = float(sum(1 for t in tgts if (t > 0).any()))
    metrics.update({
        "marker/score_mean": st.mean(scores),
        "marker/kl_mean": st.mean(kls),
        "marker/emit_rate": st.mean(parsed),
        "marker/head_p_mean": st.mean(ps) if ps else float("nan"),
        "marker/head_p_sd": st.pstdev(ps) if len(ps) > 1 else float("nan"),
    })


def _refit_step(trainer, data, extra, metrics):
    """Re-solve the head on this step's states (current weights); return the
    out-of-fold probability per sample (None where no marker). Saves the
    refit head as PT_REFIT_DIR/prob_head_refit_step<N>.pt."""
    import pathlib

    import torch

    from prob_token import pt_refit
    if "pt_feat" not in data.keys():
        raise RuntimeError("refit: no pt_feat from the actor; the worker patch did not run")
    if getattr(trainer, "_pt_refit", None) is None:
        path = pathlib.Path(trainer.config.actor_rollout_ref.model.path)
        head, _ = _load_head(str(path), "cpu")
        trainer._pt_refit_head = head.float()
        trainer._pt_refit_src = path / os.environ.get("PROB_HEAD_FILE", "prob_head.pt")
        trainer._pt_refit = pt_refit.OnPolicyRefit(
            trainer._pt_refit_head,
            max_rows=int(os.environ.get("PT_REFIT_MAX_ROWS", "1280")))
        trainer._pt_refit_n = 0
    feats = list(data["pt_feat"].unbind())
    keep = [i for i, f in enumerate(feats) if bool(torch.isfinite(f).all())]
    out = [None] * len(feats)
    if len(keep) < 8:
        metrics["refit/skipped"] = 1.0
        if head_pg_coef() > 0:
            raise RuntimeError("sampled head: fewer than 8 rows with a marker state; "
                               "the refit skipped and there is no mean to sample around")
        return out
    # one id per cluster, stable across steps, so the buffer's folds hold
    # whole clusters (uids are per step and restarted at 0 every step)
    gid = trainer.__dict__.setdefault("_pt_refit_gid", {})
    cl = [extra[i].get("pt_cluster", "") if isinstance(extra[i], dict) else "" for i in keep]
    if any(not c for c in cl):
        raise RuntimeError("refit: a rollout carries no pt_cluster (extra_info.cluster_id); "
                           "the folds would fall back to uid and leak across a cluster")
    groups = [gid.setdefault(c, len(gid)) for c in cl]
    d = os.environ.get("PT_REFIT_DIR")
    if d and _grad_head_on():
        # the pathwise term reads the head as it stood BEFORE this step's rows
        # (its fit never saw them -- like the text arm's number, which is not
        # fit to its own target); the full refit saved below has absorbed
        # them and, at small lam, nearly interpolates them (canary 342887:
        # pathwise KL 0.02 at lam 1e-7), which kills the gradient.
        pathlib.Path(d).mkdir(parents=True, exist_ok=True)
        pre = trainer._pt_refit.write_head(trainer._pt_refit_head, None).state_dict()
        torch.save({"head": pre, "step": trainer._pt_refit_n + 1},
                   pathlib.Path(d) / f"prob_head_pathwise_s{trainer._pt_refit_n + 1}.pt")
    pa = [float(extra[i]["reward_extra_info"]["p_after"]) for i in keep]
    H = torch.stack([feats[i].float().cpu() for i in keep])
    if pathwise_center():
        if not pathwise_coef() > 0:
            raise RuntimeError("PT_PATHWISE_CENTER=1 without a pathwise term")
        from prob_token.pt_refit import TARGET_EPS
        pre = trainer._pt_refit.predict(H)                    # the pathwise head
        y = torch.as_tensor(pa, dtype=pre.dtype).clamp(TARGET_EPS, 1 - TARGET_EPS)
        trainer._pt_pw_shift = float((pre - y).mean())
        metrics["pathwise/center_shift"] = trainer._pt_pw_shift
    if head_pg_coef() > 0:
        # the sampled head's mean: the same pre-step head the actor reads
        mu = trainer._pt_refit.predict_logit(H)
        trainer._pt_pg_mu = [None] * len(feats)
        for k, i in enumerate(keep):
            trainer._pt_pg_mu[i] = float(mu[k])
    p, info = trainer._pt_refit.step(H, pa, groups)
    for k, i in enumerate(keep):
        out[i] = float(p[k])
    metrics.update(info)
    trainer._pt_refit_n += 1
    d = os.environ.get("PT_REFIT_DIR")
    if d:
        pathlib.Path(d).mkdir(parents=True, exist_ok=True)
        blob = torch.load(trainer._pt_refit_src, map_location="cpu", weights_only=False)
        blob["head"] = trainer._pt_refit.write_head(trainer._pt_refit_head, None).state_dict()
        blob["refit"] = {"step": trainer._pt_refit_n, **info}
        # features at step N come from the weights after N-1 updates
        torch.save(blob, pathlib.Path(d) / f"prob_head_refit_w{trainer._pt_refit_n - 1}.pt")
    return out


def _patch_trainer():
    from verl.trainer.ppo.v1 import trainer_base as tb

    # The v1 base class. Every trainer mode inherits it; separate_async
    # overrides _compute_old_log_prob but calls super(), which lands here.
    cls = tb.PPOTrainer
    if getattr(cls, "_pt_marker_patched", False):
        return
    orig = cls._compute_old_log_prob

    def _compute_old_log_prob(self, batch, metrics):
        batch = orig(self, batch, metrics)
        rewrite_rewards(self, batch, metrics)
        return batch

    cls._compute_old_log_prob = _compute_old_log_prob
    cls._pt_marker_patched = True
    _register_dense_estimator()
    print("[marker readout] trainer patched: rm_scores come from the head", flush=True)


def _register_dense_estimator():
    """adv_estimator=pt_grpo_dense: GRPO outcome + beta * probe credit."""
    from verl.trainer.ppo import core_algos as ca
    if "pt_grpo_dense" in ca.ADV_ESTIMATOR_REGISTRY:
        return

    @ca.register_adv_est("pt_grpo_dense")
    def pt_grpo_dense(token_level_rewards, response_mask, index=None, config=None, **_):
        from prob_token.pt_rl_signals import dense_advantage
        if index is None:
            raise RuntimeError("pt_grpo_dense needs the uid groups")
        beta = dense_beta()
        if beta <= 0:
            raise RuntimeError("pt_grpo_dense without PT_DENSE_BETA > 0: the rewards are "
                               "not dense-encoded and the outcome would be misread")
        return dense_advantage(token_level_rewards, response_mask, index, beta)


def _patch_fused_norm_dtype():
    """Coerce a string dtype where it crashes: fla's FusedRMSNormGated.

    VeRL's HF save calls from_config at EVERY save; after the first, the
    text-only Qwen3.5 config's dtype is the string "bfloat16", which this norm
    passes to torch.empty, so the SECOND save dies (canary 334861: step 10
    saved, step 20 crashed).

    Patching the Auto classes' from_config does not work: transformers gives
    every Auto subclass its own from_config copy (cluster repro 335054).
    """
    import torch
    from fla.modules import fused_norm_gate as fng
    cls = fng.FusedRMSNormGated
    if getattr(cls, "_pt_dtype_patched", False):
        return
    orig = cls.__init__

    def fix(d):
        if isinstance(d, str) and isinstance(getattr(torch, d, None), torch.dtype):
            return getattr(torch, d)
        return d

    def __init__(self, *args, **kwargs):
        # (hidden_size, elementwise_affine, eps, activation, device, dtype)
        if len(args) > 5:
            args = (*args[:5], fix(args[5]), *args[6:])
        if "dtype" in kwargs:
            kwargs["dtype"] = fix(kwargs["dtype"])
        orig(self, *args, **kwargs)

    cls.__init__ = __init__
    cls._pt_dtype_patched = True


from prob_token.pt_rl_signals import (ANSWER_TAG, answer_style, ban_marker,  # noqa: E402
                                       cut_ids_at_answer, forced_suffix, marker_ban_params,
                                       stop_after_think)


def _patch_agent_loop():
    """PT_FORCE_MARKER: every rollout ends at <|prob|>.

    Sampling stops at ANSWER_TAG, or RESERVE tokens before the budget; then
    the suffix and <|prob|> are appended with response_mask 0 -- not policy
    actions, so no gradient on them, but in the sequence, so the old-log-prob
    pass reads the head at the state predicting the marker."""
    from verl.experimental.agent_loop import single_turn_agent_loop as sl

    cls = sl.SingleTurnAgentLoop
    if getattr(cls, "_pt_force_patched", False):
        return
    orig = cls.run
    RESERVE = 16

    async def run(self, sampling_params, priority=0, **kwargs):
        from prob_token.infer_readout import marker_id as _marker_id
        tok = self.tokenizer
        if getattr(self, "_pt_mid", None) is None:
            self._pt_mid = _marker_id(tok, MARKER)
            self._pt_eos = {t for t in (tok.eos_token_id, tok.pad_token_id) if t is not None}
            self._pt_reasons = answer_style(tok)
            for name in ("<|im_end|>", "<|eot_id|>", "<|return|>", "<end_of_turn>"):
                i = tok.convert_tokens_to_ids(name)
                if isinstance(i, int) and i != tok.unk_token_id:
                    self._pt_eos.add(i)
        sp = dict(sampling_params)
        after_think = stop_after_think() and self._pt_reasons == "think"
        if not after_think:               # else: run on, cut after </think> below
            sp["stop"] = [ANSWER_TAG]
            sp["include_stop_str_in_output"] = True
        sp["max_tokens"] = self.response_length - RESERVE
        banned = ban_marker()
        if banned:                            # only we append <|prob|>
            sp.update(marker_ban_params(self._pt_mid))
        out = await orig(self, sp, priority, **kwargs)
        if banned and self._pt_mid in out.response_ids:
            raise RuntimeError("PT_BAN_MARKER=1 but the policy sampled <|prob|>: "
                               "the logit_bias did not reach vLLM")
        ids = list(out.response_ids)
        mask = list(out.response_mask)
        lps = list(out.response_logprobs) if out.response_logprobs is not None else None
        while ids and ids[-1] in self._pt_eos and mask and mask[-1] == 1:
            ids.pop(); mask.pop()
            if lps is not None:
                lps.pop()
        text = tok.decode(ids, skip_special_tokens=False)
        stopped = text.rstrip().endswith(ANSWER_TAG)
        cut = None
        if after_think and self._pt_mid not in ids:
            cut = cut_ids_at_answer(ids, lambda x: tok.decode(x, skip_special_tokens=False))
        if cut is not None:                   # the answer tag after </think>
            kept, frag = cut
            ids, mask = ids[: len(kept)], mask[: len(kept)]
            if lps is not None:
                lps = lps[: len(kept)]
            add = (tok(frag, add_special_tokens=False)["input_ids"] if frag else []) + [self._pt_mid]
            kind = "tag"
        elif self._pt_mid in ids:             # already answered (no stop hit)
            kind, add = "own", []
        else:
            suf = forced_suffix(text, stopped, self._pt_reasons)
            add = (tok(suf, add_special_tokens=False)["input_ids"] if suf else []) + [self._pt_mid]
            kind = "tag" if stopped else "budget"
        ids += add; mask += [0] * len(add)
        if lps is not None:
            lps += [0.0] * len(add)
        out.response_ids = ids[: self.response_length]
        out.response_mask = mask[: self.response_length]
        if lps is not None:
            out.response_logprobs = lps[: self.response_length]
        out.extra_fields["pt_forced"] = kind
        # the refit's CV and out-of-fold folds group by cluster, not by uid:
        # a cluster's other events are near-duplicates, and grouping by the
        # per-step uid let them leak across folds (lam fell to ~1e-7, 342250-4)
        ei = kwargs.get("extra_info") or {}
        out.extra_fields["pt_cluster"] = str(ei.get("cluster_id", "")) if isinstance(ei, dict) else ""
        return out

    cls.run = run
    cls._pt_force_patched = True
    print("[marker readout] rollouts end at a forced <|prob|>", flush=True)


def install() -> None:
    if not enabled():
        return
    try:
        _patch_fused_norm_dtype()
    except ImportError:
        pass
    try:
        _patch_engine()
    except ImportError:
        pass
    try:
        _patch_trainer()
    except ImportError:
        pass
    if force_marker_on():
        try:
            _patch_agent_loop()
        except ImportError:
            pass


install()
