"""Reading the probability head off a VeRL actor forward pass.

Why this exists instead of vLLM surgery
---------------------------------------
For a **deterministic** head (Strategy A) the scalar does not have to be
produced inside the rollout at all. VeRL's rollout emits token ids only, but it
then *recomputes* log-probs with a full forward pass over the sampled sequences
(``dp_actor._forward_micro_batch`` -> ``compute_log_prob``). Within one training
step the actor weights have not changed between rollout and that recompute, so
the hidden state at the ``[PROB]`` position in the recompute pass is **exactly**
the hidden state the rollout would have produced. Reading the head there is not
an approximation.

That is only true for a deterministic head. For :class:`~prob_token.heads.BetaHead`
the sampled ``p`` *is* the action, so it must be drawn during the rollout; that
case needs :mod:`prob_token.vllm_worker`.

The actual difficulty: packed sequences
---------------------------------------
VeRL runs with ``use_remove_padding=True``, which flattens the batch to
``(1, total_nnz)`` via ``unpad_input`` before the forward pass. Hidden states
come back in that packed layout, so a ``[PROB]`` position in padded
``(batch, seq)`` coordinates is at a different index in packed coordinates. Get
this wrong and the head silently reads the hidden state of an unrelated token —
which would not crash, would not fail a shape check, and would produce a
plausible-looking but meaningless probability. This module therefore does the
index mapping in one tested place.

The off-by-one
--------------
The hidden state that *predicts* the token at position ``t`` sits at position
``t - 1``. :func:`prob_positions` returns the positions of the ``[PROB]`` tokens
themselves; :func:`readout_positions` applies the shift. Both are provided
because the input side (``e(p) = e_PROB + P f(p)``) wants the token's own
position while the output side wants the predicting position.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "PackedLayout",
    "build_packed_layout",
    "prob_positions",
    "readout_positions",
    "anchor_positions",
    "gather_padded",
    "gather_packed",
    "scatter_probabilities",
    "ReadoutError",
]


class ReadoutError(RuntimeError):
    """Raised when hidden-state indexing would be ambiguous or out of bounds."""


@dataclass(frozen=True)
class PackedLayout:
    """Mapping between padded ``(batch, seq)`` and packed ``(total_nnz,)`` indices.

    ``cu_seqlens`` is the cumulative sequence-length vector VeRL gets from
    ``unpad_input``: ``cu_seqlens[i]`` is where sequence ``i`` starts in the
    packed tensor.
    """

    cu_seqlens: torch.Tensor  # (batch + 1,) int64
    seq_lengths: torch.Tensor  # (batch,) int64
    total_nnz: int

    @property
    def batch_size(self) -> int:
        return int(self.seq_lengths.numel())

    def to_packed(self, batch_index: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        """Map padded coordinates to packed indices.

        Assumes left-padding is *already* removed, i.e. ``position`` counts from
        the first non-pad token of its sequence. Use
        :func:`build_packed_layout` and :func:`prob_positions` together, which
        handle that consistently.
        """
        starts = self.cu_seqlens[batch_index]
        lengths = self.seq_lengths[batch_index]
        if torch.any(position < 0) or torch.any(position >= lengths):
            raise ReadoutError(
                "position outside its sequence; the attention mask and the "
                "position list disagree"
            )
        return starts + position


def build_packed_layout(attention_mask: torch.Tensor) -> PackedLayout:
    """Derive the packed layout from an attention mask, as ``unpad_input`` does.

    ``attention_mask`` is ``(batch, seq)`` with 1 for real tokens. The packed
    order is row-major over real tokens, which is what ``unpad_input`` produces.
    """
    if attention_mask.dim() != 2:
        raise ReadoutError(f"attention_mask must be 2-D, got {attention_mask.shape}")
    lengths = attention_mask.sum(dim=-1).to(torch.int64)
    cu = torch.zeros(lengths.numel() + 1, dtype=torch.int64, device=lengths.device)
    torch.cumsum(lengths, dim=0, out=cu[1:])
    return PackedLayout(cu_seqlens=cu, seq_lengths=lengths, total_nnz=int(cu[-1]))


def prob_positions(
    input_ids: torch.Tensor,
    prob_token_ids: int | torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    which: str = "last",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the ``[PROB]`` position in each sequence.

    Parameters
    ----------
    prob_token_ids:
        A single id, or a tensor of ids (the whole bucket grid).
    attention_mask:
        When given, positions are returned **relative to the first real token**
        of each sequence, which is the coordinate system the packed layout uses.
        Without it, positions are absolute in the padded tensor.
    which:
        ``"last"`` (the default) takes the final occurrence, matching the
        upstream parser's "last ``<probability>`` wins" behaviour. ``"first"``
        takes the first. ``"all"`` returns every occurrence.

    Returns
    -------
    ``(batch_index, position)``. Sequences with no ``[PROB]`` token are simply
    absent from the result, so the caller can detect them by comparing
    ``batch_index`` against the batch size -- a missing marker is the
    "token-trigger instability" failure mode of brief section 21 and must be
    counted, not silently defaulted.
    """
    if which not in ("last", "first", "all"):
        raise ValueError(f"which must be last/first/all, got {which!r}")

    if isinstance(prob_token_ids, int):
        mask = input_ids == prob_token_ids
    else:
        ids = prob_token_ids.to(input_ids.device).reshape(-1)
        mask = torch.isin(input_ids, ids)

    if attention_mask is not None:
        mask = mask & attention_mask.bool()

    if which == "all":
        batch_index, position = mask.nonzero(as_tuple=True)
    else:
        # Vectorised, because this runs once per micro-batch inside the actor's
        # forward. The previous version looped in Python over
        # torch.unique(batch_index) and called .nonzero() per row; each of
        # those is a host-device synchronisation, and ~7 syncs per micro-batch
        # across ~89 micro-batches per forward defeated FSDP's
        # compute/communication overlap -- measured as actor MFU 0.069 against
        # the baseline's 0.261, a 3.5x slowdown in old_log_prob, ref and
        # update_actor while generation was unaffected.
        #
        # One reduction gives the same answer: tag each masked position with
        # its index and take the extremum along the sequence, using a sentinel
        # that loses to real positions.
        seq_len = mask.shape[-1]
        index = torch.arange(seq_len, device=mask.device).expand_as(mask)
        if which == "last":
            tagged = torch.where(mask, index, torch.full_like(index, -1))
            best = tagged.max(dim=-1).values
            found = best >= 0
        else:
            tagged = torch.where(mask, index, torch.full_like(index, seq_len))
            best = tagged.min(dim=-1).values
            found = best < seq_len
        batch_index = found.nonzero(as_tuple=True)[0]
        position = best[batch_index]

    if attention_mask is not None and batch_index.numel():
        # Shift to coordinates relative to each sequence's first real token, so
        # the result composes with PackedLayout.
        first_real = attention_mask.to(torch.int64).argmax(dim=-1)
        position = position - first_real[batch_index]

    return batch_index, position


def readout_positions(position: torch.Tensor) -> torch.Tensor:
    """Shift token positions to the positions that *predict* them (``t - 1``).

    Clamped at 0: a ``[PROB]`` at position 0 has no predecessor, which can only
    happen for a malformed sequence, and clamping keeps the gather in bounds so
    the caller's own marker-presence check reports it rather than a crash here.
    """
    return (position - 1).clamp(min=0)


#: Token ids of the OPENING ``<probability>`` tag for the Qwen3 tokenizer:
#: ``['<', 'probability', '>']``. The closing tag is ``['</', 'probability',
#: '>']`` and shares its last two ids, so the triple is what distinguishes
#: them -- matching on ``>`` alone would anchor on either.
#:
#: WHY THESE IDS ARE LOAD BEARING
#: The head is fitted at the position that PREDICTS the span's content, and
#: for a well-formed response that position is exactly this tag's ``>``. So
#: when the marker is missing, anchoring here reads the identical state the
#: head was trained on, instead of the end of the sequence. That is the
#: token-domain equivalent of forcing the answer span, and it needs no change
#: to the tokens the policy actually produced.
#:
#: tests/test_readout.py re-derives these from the checkpoint's own tokenizer
#: rather than trusting this comment.
ANSWER_OPEN_TAG_IDS = (27, 87440, 29)


def anchor_positions(
    input_ids: torch.Tensor,
    prob_token_ids: int | torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    response_start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """An anchor for **every** sequence, marker or not.

    :func:`prob_positions` omits sequences with no ``[PROB]`` token, which is
    right when a missing marker is a failure to be counted. Under the
    no-fallback design it is not an option: the probability is *always* read
    from the hidden state, never from text, so every sequence needs an anchor
    or some rows would be scored from a decimal the architecture claims not to
    use.

    The rule:

    - marker present -> the position that predicts it, exactly as
      ``prob_positions`` + ``readout_positions`` give it, so marker rows are
      read from the identical state the fitted head was trained on;
    - marker absent  -> the last real token of the sequence. Upstream's prompt
      requires the response to END with ``</probability>``, so that state has
      consumed the model's whole probability statement.

    The two anchors are *different positions*, so fallback rows are read from
    a state the head did not see in training. That is a real limitation, not a
    rounding error, which is why the returned ``used_marker`` mask exists: the
    fallback rate must be reported alongside any Brier computed this way, and
    the warm start's job is to drive it to zero.

    Returns
    -------
    ``(batch_index, position, used_marker)`` with one entry per sequence, in
    batch order. ``position`` is relative to each sequence's first real token,
    the coordinate system :class:`PackedLayout` uses.
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device
    if not 0 <= response_start <= seq_len:
        raise ReadoutError(
            f"response_start {response_start} outside the sequence length {seq_len}"
        )

    # Only look for the marker inside the RESPONSE. A prompt legitimately
    # contains the token -- the arm's format instruction names it verbatim
    # ("Emit the single token <|prob|> there") -- and anchoring on that would
    # read the hidden state of a word in the instructions.
    #
    # The masking is done on the IDS, not by handing prob_positions a
    # response-only attention mask: that function derives its coordinate origin
    # from whatever mask it is given, so a response-only mask would make
    # positions relative to the first RESPONSE token while the packed layout
    # expects them relative to the first real token of the whole sequence. That
    # mistake shifted every marker row by the prompt length and still returned
    # in-bounds indices, so it would have read an unrelated token's state.
    # Deliberately NOT via prob_positions. This function runs once per
    # micro-batch inside the actor's forward, and it already needs an answer
    # for every row, so it can be written without a single host-device
    # synchronisation -- no .nonzero(), no .item(), no boolean tensor tested in
    # Python. That matters: the readout used to cost ~7 syncs per micro-batch,
    # which across ~89 micro-batches per forward dropped actor MFU to 0.069
    # against the baseline's 0.261 and made every forward phase ~3.5x slower
    # while generation was untouched.
    if isinstance(prob_token_ids, int):
        is_marker = input_ids == prob_token_ids
    else:
        ids = prob_token_ids.to(device).reshape(-1)
        is_marker = torch.isin(input_ids, ids)

    # Only look for the marker inside the RESPONSE. A prompt legitimately
    # contains the token -- the arm's format instruction names it verbatim
    # ("Emit the single token <|prob|> there") -- and anchoring on that would
    # read the hidden state of a word in the instructions. Padding is excluded
    # for the same reason.
    index = torch.arange(seq_len, device=device).expand_as(input_ids)
    is_marker = is_marker & (index >= response_start) & attention_mask.bool()

    # Last occurrence per row, with -1 meaning "this row has no marker".
    tagged = torch.where(is_marker, index, torch.full_like(index, -1))
    last_marker = tagged.max(dim=-1).values
    used_marker = last_marker >= 0

    first_real = attention_mask.to(torch.int64).argmax(dim=-1)
    last_real = attention_mask.to(torch.int64).sum(dim=-1) - 1 + first_real

    # FALLBACK 1: the opening <probability> tag's ">", which is the position
    # that predicts whatever the model wrote in the span.
    #
    # This used to go straight to the last real token, and the docstring
    # called that "a real limitation, not a rounding error" because the head
    # never saw that state. It is avoidable: for a well-formed response the
    # state predicting the span's content IS the tag's ">", so a row that
    # wrote <|prob_in|> or a decimal can still be read exactly where the head
    # was fitted. Measured need: 34% of responses at three epochs.
    #
    # Matched as a 3-token pattern because the closing tag shares the last two
    # ids. Vectorised and sync-free, like the rest of this function.
    a, b, c = ANSWER_OPEN_TAG_IDS
    if seq_len >= 3:
        starts = ((input_ids[:, :-2] == a) & (input_ids[:, 1:-1] == b)
                  & (input_ids[:, 2:] == c))
        tag_close = torch.zeros_like(input_ids, dtype=torch.bool)
        # the ">" sits two past the pattern start
        tag_close[:, 2:] = starts
        tag_close = (tag_close & (index >= response_start)
                     & attention_mask.bool())
        tagged_tag = torch.where(tag_close, index,
                                 torch.full_like(index, -1))
        last_tag = tagged_tag.max(dim=-1).values
    else:
        last_tag = torch.full_like(last_real, -1)
    used_tag = (last_tag >= 0) & ~used_marker

    # Relative coordinates, the convention PackedLayout uses.
    last_resort = (last_real - first_real).clamp(min=0)
    tag_rel = (last_tag - first_real).clamp(min=0)
    fallback = torch.where(used_tag, tag_rel, last_resort)

    # Absolute -> first-real-token-relative, then back one position to the
    # state that PREDICTS the marker, exactly as prob_positions +
    # readout_positions would give it. Computed for every row and then
    # selected, so there is no data-dependent control flow; the clamp keeps
    # the arithmetic in bounds for rows where last_marker is the -1 sentinel
    # and the result is discarded anyway.
    relative = (last_marker - first_real).clamp(min=0)
    anchored = readout_positions(relative)
    position = torch.where(used_marker, anchored, fallback)

    batch_index = torch.arange(batch_size, device=device)
    return batch_index, position, used_marker


def gather_padded(
    hidden: torch.Tensor, batch_index: torch.Tensor, position: torch.Tensor
) -> torch.Tensor:
    """Select ``(batch, seq, hidden)`` states at the given coordinates."""
    if hidden.dim() != 3:
        raise ReadoutError(f"expected (batch, seq, hidden), got {tuple(hidden.shape)}")
    if torch.any(position >= hidden.shape[1]):
        raise ReadoutError("position beyond the sequence dimension")
    return hidden[batch_index, position]


def gather_packed(
    hidden: torch.Tensor,
    layout: PackedLayout,
    batch_index: torch.Tensor,
    position: torch.Tensor,
) -> torch.Tensor:
    """Select states from a packed ``(1, total_nnz, hidden)`` or ``(total_nnz, hidden)``.

    This is the function that matters for VeRL's ``use_remove_padding=True``
    path. The index arithmetic is the part that fails silently if done by hand.
    """
    if hidden.dim() == 3:
        if hidden.shape[0] != 1:
            raise ReadoutError(
                f"packed hidden states should have batch dim 1, got {hidden.shape[0]}"
            )
        hidden = hidden[0]
    if hidden.dim() != 2:
        raise ReadoutError(f"expected packed (total_nnz, hidden), got {tuple(hidden.shape)}")
    if hidden.shape[0] != layout.total_nnz:
        raise ReadoutError(
            f"packed hidden has {hidden.shape[0]} rows but the layout expects "
            f"{layout.total_nnz}; the attention mask does not match this tensor"
        )
    return hidden[layout.to_packed(batch_index, position)]


def scatter_probabilities(
    batch_size: int,
    batch_index: torch.Tensor,
    probabilities: torch.Tensor,
    *,
    missing_value: float = float("nan"),
) -> torch.Tensor:
    """Place per-sequence probabilities into a dense ``(batch,)`` vector.

    Sequences that never emitted a ``[PROB]`` token get ``missing_value``, which
    defaults to NaN so that a missing marker cannot be mistaken for a forecast.
    The reward layer must treat NaN as a parse failure and count it -- the same
    way the baseline counts an unparseable ``<probability>`` span -- so that the
    arms are compared on equal terms (``notes/decisions.md`` D2).
    """
    out = torch.full(
        (batch_size,), missing_value, dtype=probabilities.dtype, device=probabilities.device
    )
    out[batch_index] = probabilities
    return out
