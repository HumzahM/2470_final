"""Training signals the prob token has and text does not.

The marker arm's forecast is p = head(h), a smooth function of the hidden
state at the position that predicts <|prob|>. GRPO uses it only as a scalar
reward, exactly like text's parsed digits, so the arm was trained as text.
The true gradient of the expected reward has two parts,

    grad E[R] = E[ R * grad log pi(tokens) ]      score function (GRPO)
              + E[ grad_theta R(head(h_theta)) ]  pathwise, tokens held fixed

and GRPO drops the second (the readout ran under no_grad on a detached
state). This module holds the pure math for the two additions:

PATHWISE (PT_PATHWISE_COEF = lambda). On every rollout that emitted a marker,
add lambda * KL(p_after || head(h)) to the actor loss and backprop it through
the backbone. Exact and sample-free given the tokens. PT_PG_COEF scales the
whole GRPO loss (policy gradient AND the reference KL); 0 leaves only the
pathwise term -- the "supervised at the marker, on-policy" ablation.

DENSE (PT_DENSE_BETA = beta). The head can be read at any state, so read it
after every newline in the reasoning and give each segment the change in
forecast quality it caused: d_k = Phi_k - Phi_(k-1), Phi = -KL(p_after ||
probe). The last segment ends at the outcome reward itself, so the d_k
telescope to R - Phi_0. Token advantage = GRPO's outcome advantage + beta *
(its segment's d) / the group's reward std. CAVEAT: the head was fit at the
state predicting <|prob|>; at a newline it is off its training distribution,
so the probes are logged against the final readout (marker/probe_*) to show
whether they track it at all.
"""

from __future__ import annotations

import math

#: gold_reward's clamp, applied smoothly so the edges keep a gradient.
CLAMP = 1e-3
#: Segments per response at most; extra boundaries are thinned evenly.
MAX_SEGMENTS = 32
#: Marks a segment start whose credit is exactly 0, so it is not lost.
TINY = 1e-12


def soft_clip(p):
    """CLAMP + (1 - 2 CLAMP) p: the metric's range, without a dead gradient."""
    return CLAMP + (1.0 - 2.0 * CLAMP) * p


def bernoulli_kl(target, p):
    """KL(target || p), elementwise, torch or float -- scoring.kl_bernoulli's
    definition: the TARGET is clamped to [CLAMP, 1 - CLAMP] as the metric
    clamps it. p must already be in (0, 1) (pass it through soft_clip)."""
    try:
        import torch
        if isinstance(p, torch.Tensor):
            t = torch.as_tensor(target, dtype=p.dtype, device=p.device).clamp(CLAMP, 1 - CLAMP)
            return t * torch.log(t / p) + (1 - t) * torch.log((1 - t) / (1 - p))
    except ImportError:
        pass
    t = min(max(float(target), CLAMP), 1 - CLAMP)
    return t * math.log(t / p) + (1 - t) * math.log((1 - t) / (1 - p))


# ------------------------------------------------------------------ pathwise

def encode_target(resp_len: int, marker_idx, p_after: float):
    """Per-response-token target row: 1 + p_after at the marker, 0 elsewhere.

    Zero is the padding value of a jagged->padded conversion, so "no target"
    and "padding" coincide and a target is always > 0.
    """
    import torch
    row = torch.zeros(resp_len, dtype=torch.float32)
    if marker_idx is not None:
        row[marker_idx] = 1.0 + float(p_after)
    return row


def pathwise_loss(head_p, target, dp_size: int, global_batch_size: int):
    """sum_i KL(p_after_i || head_p_i) / global_batch_size * dp_size.

    head_p, target: (bs, resp_len), aligned like log_probs (position t holds
    the state that predicts response token t). VeRL's seq-mean
    normalisation, so micro-batches sum to the mini-batch mean and DP ranks
    average to it. Returns (loss, n_targets, kl_sum_detached).
    """
    import torch
    m = target > 0
    n = int(m.sum())
    if n == 0:
        z = head_p.sum() * 0.0          # keep the graph, contribute nothing
        return z, 0, 0.0
    pa = (target[m] - 1.0).to(head_p.dtype)
    kl = bernoulli_kl(pa, soft_clip(head_p[m]))
    loss = kl.sum() / float(global_batch_size) * float(dp_size)
    return loss, n, float(kl.detach().sum())


def pathwise_loss_token(head_p, target, dp_size: int, batch_num_tokens):
    """sum_i KL(p_after_i || head_p_i) / batch_num_tokens * dp_size.

    The marker counted as ONE response token in VeRL's token-mean -- the same
    weight each written answer token of the text arm gets in its policy loss
    (core_algos.agg_loss, token-mean). The seq-mean form above weighs it as a
    whole sequence (~2k tokens), which is why lambda had to be ~3e-4 there.
    """
    import torch
    m = target > 0
    n = int(m.sum())
    if n == 0:
        return head_p.sum() * 0.0, 0, 0.0
    if not batch_num_tokens:
        raise RuntimeError("pathwise (token): no batch_num_tokens in the actor's batch")
    pa = (target[m] - 1.0).to(head_p.dtype)
    kl = bernoulli_kl(pa, soft_clip(head_p[m]))
    loss = kl.sum() / float(batch_num_tokens) * float(dp_size)
    return loss, n, float(kl.detach().sum())


def head_pg_loss(mu_new, mu_old, z, mask, adv, sigma: float, clip: float,
                 dp_size, batch_num_tokens):
    """PPO clipped surrogate for the sampled head, one token per marker.

    z ~ N(mu_old, sigma^2) was drawn on the driver; the policy's log-density
    of it is -(z - mu)^2 / (2 sigma^2) + const, so the ratio is
    exp(lp(mu_new) - lp(mu_old)). Each marker is summed like one response
    token of VeRL's token-mean (/ batch_num_tokens * dp_size), with the row's
    own GRPO advantage. mu_new, mu_old, z, mask: (bs, resp_len); adv: (bs,).
    Returns (loss, stats)."""
    import torch
    n = int(mask.sum())
    if n == 0:
        return mu_new.sum() * 0.0, {"n": 0.0}
    if not batch_num_tokens:
        raise RuntimeError("sampled head: no batch_num_tokens in the actor's batch")
    a = adv.unsqueeze(1).expand_as(mu_new)[mask].to(mu_new.dtype)
    zz, mn, mo = z[mask].to(mu_new.dtype), mu_new[mask], mu_old[mask].to(mu_new.dtype)
    lp_new = -0.5 * ((zz - mn) / sigma) ** 2
    lp_old = -0.5 * ((zz - mo) / sigma) ** 2
    ratio = torch.exp((lp_new - lp_old).clamp(-20.0, 20.0))
    s1 = ratio * a
    s2 = ratio.clamp(1.0 - clip, 1.0 + clip) * a
    per = -torch.minimum(s1, s2)
    loss = per.sum() / float(batch_num_tokens) * float(dp_size)
    r = ratio.detach()
    stats = {"n": float(n), "ratio_mean": float(r.mean()),
             "clipfrac": float(((r < 1 - clip) | (r > 1 + clip)).float().mean()),
             "mu_shift": float((mn.detach() - mo).abs().mean()),
             "adv_abs": float(a.abs().mean())}
    return loss, stats


def head_pg_loss_centered(mu_new, c, mask, dp_size, batch_num_tokens):
    """sum_i c_i * mu_theta_i / batch_num_tokens * dp_size, c detached.

    The linear surrogate whose gradient on row i's logit is c_i: the driver's
    batch-centred on-policy policy-gradient coefficient (verl09_marker.
    head_pg_center). One response token's weight per marker."""
    import torch
    n = int(mask.sum())
    if n == 0:
        return mu_new.sum() * 0.0, {"n": 0.0}
    if not batch_num_tokens:
        raise RuntimeError("sampled head: no batch_num_tokens in the actor's batch")
    cc = c[mask].to(mu_new.dtype).detach()
    loss = (cc * mu_new[mask]).sum() / float(batch_num_tokens) * float(dp_size)
    return loss, {"n": float(n), "c_abs_mb": float(cc.abs().mean())}


# --------------------------------------------------------------------- dense

def boundary_ids(tokenizer) -> set:
    """Token ids whose text contains a newline: the reasoning's step ends."""
    ids = set()
    for tok, i in tokenizer.get_vocab().items():
        try:
            s = tokenizer.convert_tokens_to_string([tok])
        except Exception:
            continue
        if "\n" in s:
            ids.add(int(i))
    return ids


def segment_starts(resp_ids, bounds: set, end: int):
    """Starts of the segments in [0, end): 0, then the token after each
    boundary, thinned to MAX_SEGMENTS. A start must leave the segment at
    least one token and never be the last response token (the outcome slot).
    """
    starts = [0]
    for j in range(end - 1):
        if int(resp_ids[j]) in bounds and j + 1 < end:
            starts.append(j + 1)
    starts = sorted(set(starts))
    if len(starts) > MAX_SEGMENTS:
        step = len(starts) / MAX_SEGMENTS
        starts = sorted({starts[int(k * step)] for k in range(MAX_SEGMENTS)} | {0})
    return starts


def dense_row(resp_len: int, starts, probes, outcome: float, p_after: float):
    """rm_scores row carrying both signals.

    probes[k] is the head at the state predicting token starts[k] (the state
    BEFORE segment k). Phi_k = -KL(p_after || probe_k); segment k earns
    Phi_(k+1) - Phi_k, the last one outcome - Phi_last. Its credit sits at
    the segment's first token (TINY if exactly 0, so the start survives);
    the outcome sits at the last token, where GRPO's own reward goes.
    """
    import torch
    row = torch.zeros(resp_len, dtype=torch.float32)
    phis = [-bernoulli_kl(p_after, soft_clip(float(q))) for q in probes]
    phis.append(float(outcome))
    for k, s in enumerate(starts):
        if s >= resp_len - 1:
            continue
        d = phis[k + 1] - phis[k]
        row[s] = d if d != 0 else TINY
    row[resp_len - 1] = float(outcome)
    return row


def dense_advantage(token_level_rewards, response_mask, index, beta: float,
                    epsilon: float = 1e-6):
    """Token advantages from dense_row-encoded rewards.

    Outcome = the reward at each row's last valid token; GRPO-normalised
    within its uid group. Segment credit = the nonzero entries before it,
    forward-filled to the next start, divided by the batch-wide std of the
    segment credits -- so beta=1 weighs a segment like a unit of outcome
    advantage. (Dividing by the group's REWARD std instead, as first
    written, made the credit ~10x the outcome advantage: canary 341680.)
    """
    import numpy as np
    import torch
    r = token_level_rewards
    mask = response_mask.to(r.dtype)
    bs = r.shape[0]
    lens = response_mask.sum(-1).long()
    last = (lens - 1).clamp_min(0)
    outcome = r[torch.arange(bs), last]
    groups: dict = {}
    for i, u in enumerate(np.asarray(index).tolist()):
        groups.setdefault(u, []).append(i)
    mean = torch.zeros(bs, dtype=r.dtype, device=r.device)
    std = torch.ones(bs, dtype=r.dtype, device=r.device)
    for rows in groups.values():
        v = outcome[rows]
        mean[rows] = v.mean()
        std[rows] = v.std(unbiased=True) if len(rows) > 1 else torch.tensor(1.0, dtype=r.dtype)
    a_out = (outcome - mean) / (std + epsilon)
    credit = torch.zeros_like(r)
    seg_vals = []
    for i in range(bs):
        L = int(lens[i])
        if L <= 1:
            continue
        seg = r[i, : L - 1]
        nz = torch.nonzero(seg, as_tuple=True)[0].tolist()
        for k, s in enumerate(nz):
            e = nz[k + 1] if k + 1 < len(nz) else L
            credit[i, s:e] = seg[s]
            seg_vals.append(float(seg[s]))
    c_std = float(torch.tensor(seg_vals).std()) if len(seg_vals) > 1 else 1.0
    adv = (a_out.unsqueeze(1) + beta * credit / (c_std + epsilon)) * mask
    return adv, adv


# ------------------------------------------------------------ forced marker

#: Generation stops here; the marker is forced after it.
ANSWER_TAG = "<probability>"
MARKER_TOKEN = "<|prob|>"
_EOS_TEXT = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|return|>", "<end_of_turn>")


HARMONY_FINAL = "<|start|>assistant<|channel|>final<|message|>"


#: The line scripts/make_nothink_model.py prepends to a Qwen3 chat template.
#: The template then renders "<think>\n\n</think>\n\n" into the generation
#: prompt, so the response is plain prose: answer_style says "plain", or the
#: forced suffix would close a think block the response never opened.
NO_THINK_PIN = "{%- set enable_thinking = false %}"


def answer_style(tok) -> str:
    """How this model's chains reach the answer tag:

    "think"   -- a ``</think>`` block (Qwen3): "...</think>\n\n<probability>"
    "harmony" -- gpt-oss channels: "...<|end|><|start|>assistant<|channel|>final
                 <|message|><probability>"
    "plain"   -- prose, no reasoning markup (Llama-3.1, gemma-4 non-thinking):
                 "...\n\n<probability>"
    """
    try:
        v = tok.get_vocab()
    except Exception:                       # noqa: BLE001 -- keep the old behaviour
        return "think"
    if "<|channel|>" in v and "<|message|>" in v:
        return "harmony"
    if "</think>" in v and NO_THINK_PIN in (getattr(tok, "chat_template", None) or ""):
        return "plain"   # Qwen3 with thinking pinned off: the empty block is in the prompt
    return "think" if "</think>" in v else "plain"


def tokenizer_reasons(tok) -> bool:
    """Does this model write a think block? (answer_style == "think")."""
    return answer_style(tok) == "think"


def forced_suffix(response_text: str, stopped_at_tag: bool, reasons=True) -> str:
    """Text to append before the forced <|prob|>.

    Stopped at the tag: nothing (the policy wrote it). Otherwise the budget
    ran out or the model ended without the tag: close whatever is still open,
    then the tag -- the answer format the head was fit on.

    ``reasons`` is an answer_style string, or a bool (True = "think",
    False = "plain") for the callers that predate harmony.
    - think: "...</think>\n\n<probability>"; never a second </think>.
    - plain: "...<last line>\n\n<probability>"; no </think> it has no token for.
    - harmony: still in the analysis channel -> close it and open the final
      channel, as every gpt-oss SFT chain does ("<|end|><|start|>assistant
      <|channel|>final<|message|><probability>"); already in final -> the tag
      after a blank line (or directly after "<|message|>")."""
    style = reasons if isinstance(reasons, str) else ("think" if reasons else "plain")
    if stopped_at_tag:
        return ""
    if style == "plain":
        return ("" if response_text.endswith("\n\n") else "\n\n") + ANSWER_TAG
    if style == "harmony":
        if "<|channel|>final<|message|>" in response_text:
            if response_text.endswith("<|message|>") or response_text.endswith("\n\n"):
                return ANSWER_TAG
            return "\n\n" + ANSWER_TAG
        pre = "" if response_text.rstrip().endswith("<|end|>") else "<|end|>"
        return pre + HARMONY_FINAL + ANSWER_TAG
    if style != "think":
        raise ValueError(f"unknown answer style {style!r}")
    pre = "" if "</think>" in response_text else "\n</think>\n\n"
    return pre + ANSWER_TAG


def stop_after_think() -> bool:
    """PT_STOP_AFTER_THINK=1: the answer tag counts only AFTER </think>.

    The forced-marker rollout stops at the first "<probability>". A model that
    restates the instructions while thinking ("...must end with
    <probability>") is cut there, mid-thought, and its marker is read before
    any reasoning is done: phi-4-reasoning does it in 2319 of 2320 untrained
    chains (median 1982 chars in), Qwen3-8B in 5.2%. With this flag the
    sampler runs without the stop (as the text arm does) and the response is
    cut after the first tag that follows </think> (answer_cut). Per model,
    off by default, so runs made without it keep their meaning."""
    import os
    return os.environ.get("PT_STOP_AFTER_THINK", "1") == "1"


def ban_marker() -> bool:
    """PT_BAN_MARKER=1: the policy may never SAMPLE <|prob|>; only we append it.

    The marker's output row is initialised from the digit rows, so at
    temperature 1 a model writes it where a digit would go ("...go up to
    0.6<|prob|>"). The rollout then counted as already answered ("own"):
    nothing was appended and the head read that stray mid-chain state. Rates
    at RL step 0: phi-4-reasoning 70% of rollouts, Qwen3-8B ~35%, Llama
    and no-think Qwen ~6% on average. With the flag the sampler carries
    MARKER_BAN_BIAS on the marker id and a sampled marker is a hard error.
    Per model, off by default, so runs made without it keep their meaning."""
    import os
    return os.environ.get("PT_BAN_MARKER", "1") == "1"


#: vLLM logit_bias on the marker id (the OpenAI range's floor).
MARKER_BAN_BIAS = -100.0


def marker_ban_params(mid: int) -> dict:
    """The sampling-param entries that keep the policy from writing <|prob|>."""
    return {"logit_bias": {int(mid): MARKER_BAN_BIAS}}


def answer_cut(text: str) -> int | None:
    """End offset of the first ANSWER_TAG after the first </think>, or None
    (no </think>, or no tag after it)."""
    t = text.find("</think>")
    if t < 0:
        return None
    a = text.find(ANSWER_TAG, t + len("</think>"))
    return None if a < 0 else a + len(ANSWER_TAG)


def cut_ids_at_answer(ids, decode):
    """Token-level answer_cut: (kept_ids, fragment) or None.

    kept_ids is the longest prefix whose text does not run past the cut;
    fragment is the text from there to the end of the tag (usually "", or
    the tail of a tag split across the last kept token's successor), to be
    appended as forced -- loss-masked -- tokens."""
    full = decode(ids)
    end = answer_cut(full)
    if end is None:
        return None
    target = full[:end]
    lo, hi = 0, len(ids)                # smallest k with answer_cut(prefix) set
    while lo < hi:
        mid = (lo + hi) // 2
        if answer_cut(decode(ids[:mid])) is not None:
            hi = mid
        else:
            lo = mid + 1
    k = lo
    if decode(ids[:k]) == target:
        return list(ids[:k]), ""
    head = decode(ids[: k - 1])
    if not target.startswith(head):
        raise RuntimeError("cut_ids_at_answer: prefix decode is not a prefix of the text")
    return list(ids[: k - 1]), target[len(head):]


def force_marker_text(completion: str, reasons=True):
    """(completion ending at a forced <|prob|>, kind): the eval's version of
    the rollout patch. kind is "own" (already has one), "tag" (stopped at
    the answer tag) or "budget"."""
    if MARKER_TOKEN in completion:
        return completion, "own"
    c = completion
    if stop_after_think():
        end = answer_cut(c)
        if end is not None:
            return c[:end] + MARKER_TOKEN, "tag"
    changed = True
    while changed:
        changed = False
        for e in _EOS_TEXT:
            if c.rstrip().endswith(e):
                c = c.rstrip()[: -len(e)]
                changed = True
    stopped = c.rstrip().endswith(ANSWER_TAG)
    if stopped:
        c = c.rstrip()
    return c + forced_suffix(c, stopped, reasons) + MARKER_TOKEN, ("tag" if stopped else "budget")
