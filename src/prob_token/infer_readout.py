"""Read the native probability at INFERENCE, not during training.

``ActorProbReadout`` hooks ``lm_head`` inside VeRL's actor and gathers the
final hidden state at the marker. Nothing could do that outside training, which
is why every loop, sigma and precision run so far used text only and the
``exact`` arm was a stand-in for a readout rather than the readout.

HOW THE MARKER'S HIDDEN STATE IS OBTAINED
-----------------------------------------
Generate, then run ONE forward over ``prompt + completion`` with
``output_hidden_states=True`` and gather the last layer at the marker's
position.

That is deliberately not the clever route. ``generate`` can return hidden
states per step, but the indexing is off by one in a way that is easy to get
backwards: at decode step t the model consumes the token emitted at t-1, so
the state "at the marker" is produced by the step AFTER the marker is emitted.
A second forward over the finished sequence has no such ambiguity and is
identical to what training does -- the marker's position, last layer, after
attending to everything before it. It costs one extra forward per sequence
against a generation of hundreds of tokens.

DETERMINISM
-----------
``head(hidden, sample=False).probability``. Sampling the readout cost 0.0165
of Brier in training -- four times the noise floor and larger than any
difference between arms -- so the read is deterministic here too, and a
sampled read is not reachable through this class.
"""

from __future__ import annotations

import pathlib
import re

import torch

from prob_token.readout import readout_positions


class NativeReadoutUnavailable(RuntimeError):
    """Raised where silence would mean a marker arm scored as a text arm."""


def load_head(path: pathlib.Path):
    """Rebuild a trained head from its checkpoint and provenance.

    Same construction as ``scripts/diagnose_head.py``, which is the only other
    consumer, so a head cannot be rebuilt two different ways.
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if "spec" not in blob:
        raise NativeReadoutUnavailable(
            f"{path} carries no 'spec', so the head cannot be rebuilt. "
            "prepare_arm_checkpoints.py wrote weights only in checkpoints "
            "produced before 2026-10-16; re-run the surgery, which takes "
            "under a minute, rather than guessing the architecture from "
            "tensor shapes."
        )
    spec = blob["spec"]
    # ONE dispatch: heads.build_from_spec. This function used to re-enumerate
    # the variants by hand -- bucket_<N>, digits_bX_dY, else
    # EncoderSimilarityHead(build_encoder(variant)) -- and ScalarSigmoidHead
    # was never added, so it fell through to the ENCODER registry and raised
    #
    #   KeyError: unknown encoder 'scalar_sigmoid'
    #
    # That killed job 294767 and means the inference path could never load a
    # sigmoid head at all, while the arm had been the project default for
    # weeks. build_from_spec's own docstring describes this exact failure --
    # it was fixed in actor_readout._load_head and this was the THIRD copy,
    # which never got it. The docstring here even claimed the construction
    # matched diagnose_head.py "so a head cannot be rebuilt two different
    # ways", while being a separate implementation that could and did drift.
    from prob_token.heads import build_from_spec

    from prob_token.heads import head_layer, head_read_at

    head = build_from_spec(spec)
    head.load_state_dict(blob["head"])
    # the depth it reads travels WITH the head, so every reader of a loaded
    # head (read_probabilities, the RL worker) reads where it was fit
    head.read_layer = head_layer(spec)
    head.read_at = head_read_at(spec)
    return head.eval(), spec


def marker_id(tokenizer, marker: str = "<|prob|>") -> int:
    """The marker's id, refusing the silent failure.

    A tokenizer that does not know the marker returns ``unk`` or splits it
    into pieces, and then nothing matches, no probability is ever read, and
    the arm quietly becomes a text arm with a strange token in its output.
    """
    ids = tokenizer.convert_tokens_to_ids([marker])
    got = ids[0] if isinstance(ids, (list, tuple)) else ids
    if got is None or got == getattr(tokenizer, "unk_token_id", None):
        raise NativeReadoutUnavailable(
            f"{marker!r} is not a single token in this tokenizer. The merged "
            "checkpoint is missing its added_tokens, so a marker arm would "
            "silently score as a text arm."
        )
    return int(got)


# ---------------------------------------------------------------- gpt-oss
# transformers has no SDPA path for gpt-oss's attention sinks, so its readout
# runs EAGER attention, which materialises (batch, 64 heads, L, L) scores at
# once: one 8.9k-token completion in a batch of 8 asked for 75 GiB (job
# 347459). Each query row's softmax is independent, so the same math in query
# blocks is exact and peaks at ~ATTN_BLOCK_BYTES per block. Inference only.
ATTN_BLOCK_BYTES = 2 * 1024 ** 3


def chunked_sink_attention(orig):
    """A drop-in for modeling_gpt_oss.eager_attention_forward that processes
    queries in blocks; identical output, attn_weights not returned."""
    import torch
    import torch.nn.functional as F

    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        b, h, q_len, _ = query.shape
        k_len = key.shape[-2]
        block = max(16, int(ATTN_BLOCK_BYTES // max(1, b * h * k_len * query.element_size())))
        if module.training or q_len <= block:
            return orig(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
        g = module.num_key_value_groups
        k = key.repeat_interleave(g, dim=1) if g > 1 else key
        v = value.repeat_interleave(g, dim=1) if g > 1 else value
        outs = []
        for s0 in range(0, q_len, block):
            q = query[:, :, s0:s0 + block]
            w = torch.matmul(q, k.transpose(2, 3)) * scaling
            if attention_mask is not None:
                m = attention_mask[:, :, s0:s0 + block] if attention_mask.shape[-2] == q_len else attention_mask
                w = w + m
            sinks = module.sinks.reshape(1, -1, 1, 1).expand(b, -1, q.shape[-2], -1)
            c = torch.cat([w, sinks], dim=-1)
            c = c - c.max(dim=-1, keepdim=True).values
            p = F.softmax(c, dim=-1, dtype=c.dtype)[..., :-1].to(v.dtype)
            outs.append(torch.matmul(p, v))
        return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None

    return forward


class _gpt_oss_chunked_attention:
    """Swap gpt-oss's eager attention for the blocked one for the duration
    of a readout (the attention module looks the function up at call time)."""

    def __init__(self, model):
        self.on = getattr(getattr(model, "config", None), "model_type", None) == "gpt_oss"

    def __enter__(self):
        if self.on:
            from transformers.models.gpt_oss import modeling_gpt_oss as mg
            self.mg, self.orig = mg, mg.eager_attention_forward
            mg.eager_attention_forward = chunked_sink_attention(self.orig)
        return self

    def __exit__(self, *exc):
        if self.on:
            self.mg.eager_attention_forward = self.orig
        return False


@torch.no_grad()
def read_probabilities(
    model,
    tokenizer,
    prompts: list[str],
    completions: list[str],
    marker: int,
    head,
    *,
    batch_size: int = 8,
    which: str = "last",
    dump_layers: tuple[int, ...] = (),
    dump: list | None = None,
    layer: int | None = None,
) -> list[float | None]:
    """The deterministic native probability at each sequence's marker.

    ``which`` selects the occurrence when a completion emits several:
    ``"last"`` matches the prompt's demand that the answer END with the
    probability, and matches ``parse_probability``'s choice on the text side
    so the two channels are read under the same rule.

    Returns ``None`` where the completion carries no marker -- a format
    failure, not a probability, and scoring it as one is what cost job 260281.
    """
    out: list[float | None] = []
    device = next(model.parameters()).device
    dtype = next(head.parameters()).dtype
    # dump_layers: also keep, per row, the state predicting the marker at these
    # decoder depths (hidden_states[L] numbering: L = output of layer L, the
    # last L = the final-norm state the head reads) -- appended to ``dump`` as
    # a (len(dump_layers), H) float16 tensor, or None where no marker.
    # layer: the depth the HEAD reads (heads.head_layer(spec)); None or the
    # last layer = the final-norm state, as every head before layer heads.
    if layer is None:
        layer = getattr(head, "read_layer", None)
    captured: dict = {}
    hooks = []
    if dump_layers and dump is None:
        raise ValueError("dump_layers needs a dump list")
    hook_layers = tuple(dump_layers) + ((layer,) if layer is not None else ())
    head_L = None
    if hook_layers:
        base_ = getattr(model, "model", model)
        layers_ = getattr(base_, "layers", None)
        if layers_ is None:                     # gemma-4: model.model.language_model.layers
            layers_ = getattr(getattr(base_, "language_model", None), "layers", None)
        if layers_ is None:
            raise RuntimeError("layer readout: the base model has no .layers")
        n_l = len(layers_)
        if layer is not None:
            if not 1 <= layer <= n_l:
                raise ValueError(f"head layer {layer} outside 1..{n_l}")
            head_L = layer if layer < n_l else None
        for L in sorted(set(hook_layers)):
            if not 1 <= L <= n_l:
                raise ValueError(f"dump layer {L} outside 1..{n_l}")
            if L == n_l:
                continue                        # the final-norm state below

            def _hook(_m, _i, o, L=L):
                captured[L] = (o[0] if isinstance(o, tuple) else o).detach()
            hooks.append(layers_[L - 1].register_forward_hook(_hook))
    for start in range(0, len(prompts), batch_size):
        chunk_p = prompts[start:start + batch_size]
        chunk_c = completions[start:start + batch_size]
        texts = [p + c for p, c in zip(chunk_p, chunk_c)]
        # Offsets, so a marker in the PROMPT can never be mistaken for the
        # answer.
        #
        # The treatment prompt instructs "Emit the single token <|prob|>
        # there", so every prompt contains a marker. Taking the last marker of
        # prompt+completion therefore returns the INSTRUCTION's hidden state
        # whenever the completion emitted nothing -- a probability read off a
        # sentence that is not a forecast. Job 277913 reported "300/300
        # markers read" while its own usage gate measured 39.7% of completions
        # carrying no probability at all; about 119 of those 300 were the
        # instruction.
        #
        # Character offsets rather than a prompt token count, because
        # tokenizing prompt+completion does not always split at the same place
        # as tokenizing them separately, and a seam off by one token is the
        # same bug again.
        try:
            enc = tokenizer(texts, return_tensors="pt", padding=True,
                            truncation=False,
                            return_offsets_mapping=True)
            offsets = enc.get("offset_mapping")
        except TypeError:
            # A slow tokenizer cannot return offsets. Fall back to the
            # prompt's token COUNT, which is weaker -- tokenizing
            # prompt+completion need not split at the same place as
            # tokenizing them apart, so the boundary can be off by a token --
            # but still bounded to roughly the completion, where reading the
            # instruction instead is unbounded.
            enc = tokenizer(texts, return_tensors="pt", padding=True,
                            truncation=False)
            offsets = None
        prompt_chars = [len(p) for p in chunk_p]
        prompt_tokens = None
        if offsets is None:
            prompt_tokens = [
                len(tokenizer(p, add_special_tokens=False)["input_ids"])
                for p in chunk_p
            ]
        # ONE place where anything moves to the device, and offset_mapping
        # goes with it. Popping it before this line left it on the CPU and the
        # position mask -- which ANDs it with the CUDA attention mask -- died
        # with "found at least two devices" (job 278068). Taking it out of the
        # dict after the move makes the mismatch unconstructible rather than
        # merely fixed.
        enc = {k: v.to(device) for k, v in enc.items()}
        offsets = enc.pop("offset_mapping", None)
        # The BASE model, not the LM head, and no output_hidden_states.
        #
        # hidden_states materialises all 37 layers when the head reads exactly
        # one, which is a 37x memory cost for nothing: job 277642 OOM'd trying
        # to allocate 3.80 GiB after vLLM left 7.47 GiB reserved-but-unallocated
        # on an 80 GB card. Reasoning responses made it bite -- a 4k prompt plus
        # a 1,100-token chain is 5k positions, where the belief task's 40 fit
        # easily. last_hidden_state is the same tensor hidden_states[-1] was,
        # since the final norm is applied before it is collected.
        base = getattr(model, "model", None)
        with _gpt_oss_chunked_attention(model):
            if base is not None:
                hidden = base(input_ids=enc["input_ids"],
                              attention_mask=enc.get("attention_mask")
                              ).last_hidden_state
            else:
                hidden = model(**enc, output_hidden_states=True).hidden_states[-1]
        ids = enc["input_ids"]
        for row in range(ids.shape[0]):
            # Only positions inside the real sequence; padding must never be
            # read, and a right-padded batch would otherwise hand the head a
            # pad embedding.
            mask = enc.get("attention_mask")
            valid = (mask[row] == 1) if mask is not None else torch.ones_like(ids[row], dtype=torch.bool)
            in_completion = valid
            if offsets is None and prompt_tokens is not None:
                first_real = int(valid.nonzero(as_tuple=True)[0][0]) \
                    if bool(valid.any()) else 0
                boundary = first_real + prompt_tokens[row]
                idx = torch.arange(ids.shape[1], device=ids.device)
                in_completion = valid & (idx >= boundary)
            elif offsets is not None:
                # A token belongs to the completion when it STARTS at or after
                # the prompt's last character. Tokens with a zero-width span
                # are specials and carry no text.
                starts = offsets[row, :, 0]
                ends = offsets[row, :, 1]
                in_completion = (valid & (ends > starts)
                                 & (starts >= prompt_chars[row]))
            hits = ((ids[row] == marker) & in_completion).nonzero(
                as_tuple=True)[0]
            if hits.numel() == 0:
                out.append(None)
                if dump_layers:
                    dump.append(None)
                continue
            pos = hits[-1] if which == "last" else hits[0]
            if dump_layers:
                rp = pos if getattr(head, "read_at", "before") == "marker" else readout_positions(pos)
                n_l = len(getattr(getattr(model, "model", model), "layers"))
                dump.append(torch.stack([
                    (hidden if L == n_l else captured[L])[row, rp].float().cpu().half()
                    for L in dump_layers]))
            # t-1: the state that PREDICTS the marker, which is the only
            # position a head trained for this project has ever seen.
            #
            # This read t, the state whose INPUT is the marker and whose job is
            # to predict </probability>. Two different vectors. fit_prob_head
            # extracts at t-1 ("that is readout.readout_positions' shift"), and
            # the RL path reads t-1 through anchor_positions, so a head fitted
            # for RL and read here was handed features it was never fitted on.
            #
            # It did not corrupt the step-0 numbers of 2026-10-18: that head
            # came from fit_head_joint.py, which fitted AND read at t, so it
            # was self-consistent. It would have corrupted every eval of the
            # warm-start head from here on, which is fitted at t-1.
            src = hidden if head_L is None else captured[head_L]
            # read_at "marker" (heads.head_read_at): the state AT the marker
            rpos = pos if getattr(head, "read_at", "before") == "marker" else readout_positions(pos)
            h = src[row, rpos].to(dtype).unsqueeze(0)
            p = head(h, sample=False).probability
            out.append(float(p.reshape(-1)[0]))
    for hk in hooks:
        hk.remove()
    return out


#: The canonical answer span the readout wants to see.
_ANSWER_SPAN = "<probability>{marker}</probability>"
_RE_SPAN = re.compile(r"<probability>(.*?)</probability>", re.DOTALL)


def force_marker_span(completion: str, marker: str = "<|prob|>") -> tuple[str, str]:
    """Guarantee a readable marker, and say what had to be done.

    WHY THIS IS LEGITIMATE AND NOT A PATCH OVER A BAD RESULT
    --------------------------------------------------------
    The marker carries no information. It is a POINTER to the position whose
    hidden state holds the forecast, and the forecast is computed by the
    reasoning that precedes it either way. Whether the model manages to emit
    an unfamiliar token is a format question, and this project already decided
    it is not the question being measured: ``readout.anchor_positions`` exists
    to give "an anchor for EVERY sequence, marker or not", because "the
    probability is ALWAYS read from the hidden state, never from text". The RL
    path has therefore never needed the token to appear. Only the eval path
    did, which is an inconsistency between the two rather than a property of
    the architecture.

    Forcing also puts the read back ON distribution. The head is fitted at the
    position that predicts ``<|prob|>``; anchoring at some other last token
    when the marker is missing hands it a state it never saw, which is the
    weaker of the two options and the one anchor_positions has to take.

    WHAT MUST STILL BE REPORTED
    ---------------------------
    The natural emission rate. Forcing changes the question from "does the
    model use its channel" to "can the channel carry the forecast", and both
    are real; hiding the first inside the second would be the dishonest
    version of this. The returned reason is what makes that reportable.

    Returns ``(text, reason)`` where reason is one of ``"native"`` (already
    correct), ``"substituted"`` (a span existed holding something else, such
    as the twin ``<|prob_in|>`` or a decimal), or ``"appended"`` (no span at
    all).
    """
    spans = list(_RE_SPAN.finditer(completion))
    if spans:
        last = spans[-1]
        if last.group(1).strip() == marker:
            return completion, "native"
        return (completion[: last.start(1)] + marker
                + completion[last.end(1):]), "substituted"
    return (completion.rstrip() + "\n\n"
            + _ANSWER_SPAN.format(marker=marker)), "appended"
