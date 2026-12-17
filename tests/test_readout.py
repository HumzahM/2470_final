"""Tests for hidden-state readout, including the packed-sequence layout.

The packed path is the dangerous one: a wrong index reads an unrelated token's
hidden state, which crashes nothing, fails no shape check, and yields a
plausible but meaningless probability. The central test here
(``test_packed_and_padded_gathers_agree``) pins padded and packed gathers
against each other, which is the only way to catch that.
"""

from __future__ import annotations

import pytest
import pathlib
import torch

from prob_token.readout import (
    ReadoutError,
    anchor_positions,
    build_packed_layout,
    gather_packed,
    gather_padded,
    prob_positions,
    readout_positions,
    scatter_probabilities,
)

PROB_ID = 900
OTHER_PROB_IDS = torch.tensor([900, 901, 902])


def _batch():
    """Three right-padded sequences with [PROB] at different positions."""
    input_ids = torch.tensor(
        [
            [10, 11, PROB_ID, 12, 0],  # len 4, marker at 2
            [20, PROB_ID, 0, 0, 0],  # len 2, marker at 1
            [30, 31, 32, 33, PROB_ID],  # len 5, marker at 4
        ]
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1],
        ]
    )
    return input_ids, attention_mask


# --------------------------------------------------------------------------- #
# Finding the marker
# --------------------------------------------------------------------------- #


def test_finds_the_marker_in_each_sequence():
    input_ids, mask = _batch()
    batch_index, position = prob_positions(input_ids, PROB_ID)
    assert batch_index.tolist() == [0, 1, 2]
    assert position.tolist() == [2, 1, 4]


def test_accepts_a_set_of_bucket_ids():
    input_ids = torch.tensor([[1, 901, 2], [1, 2, 902]])
    batch_index, position = prob_positions(input_ids, OTHER_PROB_IDS)
    assert batch_index.tolist() == [0, 1]
    assert position.tolist() == [1, 2]


def test_last_occurrence_wins_matching_the_upstream_parser():
    """Upstream takes the last <probability> span; the marker must match."""
    input_ids = torch.tensor([[PROB_ID, 5, PROB_ID, 6]])
    _, position = prob_positions(input_ids, PROB_ID, which="last")
    assert position.tolist() == [2]
    _, first = prob_positions(input_ids, PROB_ID, which="first")
    assert first.tolist() == [0]


def test_all_occurrences_can_be_returned():
    input_ids = torch.tensor([[PROB_ID, 5, PROB_ID, 6]])
    batch_index, position = prob_positions(input_ids, PROB_ID, which="all")
    assert batch_index.tolist() == [0, 0]
    assert position.tolist() == [0, 2]


def test_sequences_without_a_marker_are_absent_not_defaulted():
    """A missing marker must be detectable, not silently given a value.

    This is the "token-trigger instability" failure mode of brief section 21: it
    has to be counted as a format failure the same way the baseline's
    unparseable span is, or the arms are not compared on equal terms.
    """
    input_ids = torch.tensor([[1, 2, 3], [1, PROB_ID, 3]])
    batch_index, _ = prob_positions(input_ids, PROB_ID)
    assert batch_index.tolist() == [1]
    assert batch_index.numel() < input_ids.shape[0]


def test_padding_is_excluded_when_the_mask_is_given():
    """A marker id appearing in the pad region must not be picked up."""
    input_ids = torch.tensor([[10, PROB_ID, PROB_ID]])
    mask = torch.tensor([[1, 1, 0]])  # last position is padding
    _, position = prob_positions(input_ids, PROB_ID, mask)
    assert position.tolist() == [1]


def test_invalid_which_raises():
    with pytest.raises(ValueError):
        prob_positions(torch.tensor([[1]]), PROB_ID, which="middle")


# --------------------------------------------------------------------------- #
# The off-by-one
# --------------------------------------------------------------------------- #


def test_readout_position_is_one_before_the_token():
    """The hidden state that predicts token t lives at t-1."""
    assert readout_positions(torch.tensor([2, 1, 4])).tolist() == [1, 0, 3]


def test_readout_position_clamps_at_zero():
    assert readout_positions(torch.tensor([0])).tolist() == [0]


# --------------------------------------------------------------------------- #
# Packed layout
# --------------------------------------------------------------------------- #


def test_layout_matches_the_mask():
    _, mask = _batch()
    layout = build_packed_layout(mask)
    assert layout.seq_lengths.tolist() == [4, 2, 5]
    assert layout.cu_seqlens.tolist() == [0, 4, 6, 11]
    assert layout.total_nnz == 11
    assert layout.batch_size == 3


def test_layout_rejects_wrong_rank():
    with pytest.raises(ReadoutError, match="2-D"):
        build_packed_layout(torch.ones(2, 3, 4))


def test_packed_index_arithmetic():
    _, mask = _batch()
    layout = build_packed_layout(mask)
    # Sequence 1 starts at 4, so its position 1 is packed index 5.
    packed = layout.to_packed(torch.tensor([0, 1, 2]), torch.tensor([2, 1, 4]))
    assert packed.tolist() == [2, 5, 10]


def test_packed_index_rejects_out_of_sequence_positions():
    _, mask = _batch()
    layout = build_packed_layout(mask)
    with pytest.raises(ReadoutError, match="outside its sequence"):
        layout.to_packed(torch.tensor([1]), torch.tensor([3]))  # seq 1 has length 2


def _pack(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Row-major gather of real tokens, exactly what unpad_input produces."""
    return hidden[mask.bool()]


def test_packed_and_padded_gathers_agree():
    """The test that matters: identical hidden states, two index paths.

    If the packed arithmetic is wrong, this is the only check that notices --
    shapes and dtypes would all still be correct.
    """
    torch.manual_seed(0)
    input_ids, mask = _batch()
    hidden = torch.randn(3, 5, 8)

    abs_batch, abs_pos = prob_positions(input_ids, PROB_ID)
    from_padded = gather_padded(hidden, abs_batch, readout_positions(abs_pos))

    rel_batch, rel_pos = prob_positions(input_ids, PROB_ID, mask)
    layout = build_packed_layout(mask)
    from_packed = gather_packed(
        _pack(hidden, mask), layout, rel_batch, readout_positions(rel_pos)
    )

    assert from_padded.shape == from_packed.shape == (3, 8)
    assert torch.allclose(from_padded, from_packed, atol=0.0)


def test_packed_gather_agrees_under_left_padding():
    """Left padding is where naive index arithmetic goes wrong.

    With left padding the first real token is not at position 0, so a position
    taken from the padded tensor is offset from its packed counterpart.
    """
    torch.manual_seed(1)
    input_ids = torch.tensor(
        [
            [0, 0, 10, PROB_ID, 11],  # left-padded, marker at absolute 3
            [0, 20, 21, PROB_ID, 22],  # left-padded, marker at absolute 3
        ]
    )
    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
    hidden = torch.randn(2, 5, 6)

    abs_batch, abs_pos = prob_positions(input_ids, PROB_ID)
    from_padded = gather_padded(hidden, abs_batch, readout_positions(abs_pos))

    rel_batch, rel_pos = prob_positions(input_ids, PROB_ID, mask)
    # Relative positions differ from absolute: offsets 1 and 2 respectively.
    assert rel_pos.tolist() == [1, 2]
    layout = build_packed_layout(mask)
    from_packed = gather_packed(
        _pack(hidden, mask), layout, rel_batch, readout_positions(rel_pos)
    )
    assert torch.allclose(from_padded, from_packed, atol=0.0)


def test_packed_gather_accepts_the_leading_batch_dim_verl_uses():
    torch.manual_seed(2)
    input_ids, mask = _batch()
    hidden = torch.randn(3, 5, 8)
    packed = _pack(hidden, mask)
    layout = build_packed_layout(mask)
    batch_index, position = prob_positions(input_ids, PROB_ID, mask)

    flat = gather_packed(packed, layout, batch_index, position)
    with_dim = gather_packed(packed.unsqueeze(0), layout, batch_index, position)
    assert torch.allclose(flat, with_dim, atol=0.0)


def test_packed_gather_rejects_a_mismatched_tensor():
    """Guards against pairing hidden states with the wrong attention mask."""
    _, mask = _batch()
    layout = build_packed_layout(mask)
    with pytest.raises(ReadoutError, match="does not match"):
        gather_packed(torch.randn(7, 8), layout, torch.tensor([0]), torch.tensor([0]))


def test_packed_gather_rejects_a_real_batch_dim():
    _, mask = _batch()
    layout = build_packed_layout(mask)
    with pytest.raises(ReadoutError, match="batch dim 1"):
        gather_packed(torch.randn(3, 11, 8), layout, torch.tensor([0]), torch.tensor([0]))


def test_padded_gather_rejects_wrong_rank_and_range():
    with pytest.raises(ReadoutError, match="batch, seq, hidden"):
        gather_padded(torch.randn(5, 8), torch.tensor([0]), torch.tensor([0]))
    with pytest.raises(ReadoutError, match="beyond the sequence"):
        gather_padded(torch.randn(1, 3, 8), torch.tensor([0]), torch.tensor([9]))


# --------------------------------------------------------------------------- #
# Scattering back
# --------------------------------------------------------------------------- #


def test_scatter_fills_missing_sequences_with_nan():
    out = scatter_probabilities(4, torch.tensor([0, 2]), torch.tensor([0.3, 0.7]))
    assert out[0] == pytest.approx(0.3)
    assert out[2] == pytest.approx(0.7)
    assert torch.isnan(out[1]) and torch.isnan(out[3])


def test_scatter_nan_marks_a_format_failure_not_a_forecast():
    """NaN is deliberate: a missing marker must not look like a probability."""
    out = scatter_probabilities(2, torch.tensor([1]), torch.tensor([0.5]))
    assert torch.isnan(out).sum() == 1
    # And it is distinguishable from every legal probability.
    assert not (out[0] >= 0) and not (out[0] <= 1)


def test_scatter_can_use_an_explicit_fallback():
    out = scatter_probabilities(
        3, torch.tensor([1]), torch.tensor([0.5]), missing_value=0.5
    )
    assert out.tolist() == [0.5, 0.5, 0.5]


# --------------------------------------------------------------------------- #
# End to end against a head
# --------------------------------------------------------------------------- #


def test_end_to_end_packed_readout_through_a_head():
    from prob_token.heads import ScalarSigmoidHead

    torch.manual_seed(3)
    input_ids, mask = _batch()
    hidden = torch.randn(3, 5, 16) * 3.0
    head = ScalarSigmoidHead(16)

    layout = build_packed_layout(mask)
    batch_index, position = prob_positions(input_ids, PROB_ID, mask)
    states = gather_packed(
        _pack(hidden, mask), layout, batch_index, readout_positions(position)
    )
    p = head.predict(states)
    dense = scatter_probabilities(3, batch_index, p)

    assert dense.shape == (3,)
    assert torch.all((dense > 0) & (dense < 1))
    assert torch.allclose(dense, torch.full_like(dense, 0.5), atol=1e-6)


def test_end_to_end_gradient_reaches_the_backbone_through_the_packed_gather():
    """The gather must not break the graph, or the LM never learns from the head."""
    from prob_token.heads import ScalarSigmoidHead

    torch.manual_seed(4)
    input_ids, mask = _batch()
    hidden = torch.randn(3, 5, 16, requires_grad=True)
    head = ScalarSigmoidHead(16)
    with torch.no_grad():
        head.proj.weight.add_(torch.randn_like(head.proj.weight) * 0.1)

    layout = build_packed_layout(mask)
    batch_index, position = prob_positions(input_ids, PROB_ID, mask)
    packed = hidden[mask.bool()]
    states = gather_packed(packed, layout, batch_index, readout_positions(position))
    head.forward(states).probability.sum().backward()

    assert hidden.grad is not None
    assert float(hidden.grad.abs().sum()) > 0
    # Gradient lands only on the readout positions, nowhere else.
    touched = (hidden.grad.abs().sum(dim=-1) > 0).nonzero().tolist()
    assert touched == [[0, 1], [1, 0], [2, 3]]


# ─── anchor_positions: the no-fallback design's uniform anchor ──────────────
#
# Under the design where the probability is ALWAYS read from the hidden state,
# every sequence needs an anchor. prob_positions omits sequences with no
# marker, which would leave those rows to be scored from a text decimal the
# architecture claims not to use.

MARKER_ID = 151669


def _three_sequences():
    """row0 marker in response, row1 no marker, row2 marker only in the PROMPT."""
    ids = torch.tensor([
        [0, 0, 7, 8, 9, MARKER_ID, 10, 0],
        [0, 0, 7, 8, 9, 11, 12, 0],
        [0, 0, MARKER_ID, 8, 9, 11, 0, 0],
    ])
    mask = torch.tensor([
        [0, 0, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
    ])
    return ids, mask


def test_anchor_positions_covers_every_sequence():
    from prob_token.readout import anchor_positions

    ids, mask = _three_sequences()
    batch_index, position, used = anchor_positions(
        ids, MARKER_ID, mask, response_start=4
    )
    assert batch_index.tolist() == [0, 1, 2]
    assert position.numel() == ids.shape[0]
    assert used.tolist() == [True, False, False]


def test_anchor_uses_the_predicting_position_for_marker_rows():
    """Must match prob_positions + readout_positions exactly.

    Marker rows have to be read from the identical state the fitted head was
    trained on, or the head is being applied off-distribution.
    """
    from prob_token.readout import (
        anchor_positions,
        prob_positions,
        readout_positions,
    )

    ids, mask = _three_sequences()
    _, position, used = anchor_positions(ids, MARKER_ID, mask, response_start=4)
    b_ref, p_ref = prob_positions(ids[:1], MARKER_ID, mask[:1], which="last")
    assert used[0]
    assert position[0].item() == readout_positions(p_ref)[0].item()


def test_a_marker_in_the_prompt_is_ignored():
    """The arm's format instruction contains the token verbatim.

    "Emit the single token <|prob|> there" is in every treatment prompt, so
    anchoring on the first match in the full sequence would read the hidden
    state of a word in the instructions.
    """
    from prob_token.readout import anchor_positions

    ids, mask = _three_sequences()
    _, position, used = anchor_positions(ids, MARKER_ID, mask, response_start=4)
    assert not used[2], "a prompt-side marker must not count as the channel firing"
    # falls back to the last real token: 4 real tokens from index 2 -> relative 3
    assert position[2].item() == 3


def test_fallback_is_the_last_real_token():
    from prob_token.readout import anchor_positions

    ids, mask = _three_sequences()
    _, position, used = anchor_positions(ids, MARKER_ID, mask, response_start=4)
    assert not used[1]
    assert position[1].item() == 3 + 1  # 5 real tokens -> last relative index 4


def test_anchor_composes_with_the_packed_layout():
    """The whole point: these coordinates must survive unpad_input's flattening.

    A wrong frame here still produces in-bounds indices, so it would read an
    unrelated token's state with no crash and no shape error.
    """
    from prob_token.readout import (
        anchor_positions,
        build_packed_layout,
        gather_packed,
    )

    ids, mask = _three_sequences()
    batch_index, position, _ = anchor_positions(
        ids, MARKER_ID, mask, response_start=4
    )
    layout = build_packed_layout(mask)
    # one feature per packed slot, equal to its own packed index
    hidden = torch.arange(int(mask.sum()), dtype=torch.float32).reshape(-1, 1)
    got = gather_packed(hidden, layout, batch_index, position).flatten().tolist()
    # row0: 5 real from packed 0 -> 0+2=2 | row1: 5 real from 5 -> 5+4=9
    # row2: 4 real from 10 -> 10+3=13
    assert got == [2.0, 9.0, 13.0]


def test_anchor_rejects_an_out_of_range_response_start():
    from prob_token.readout import ReadoutError, anchor_positions

    ids, mask = _three_sequences()
    with pytest.raises(ReadoutError):
        anchor_positions(ids, MARKER_ID, mask, response_start=99)


def test_anchor_handles_a_batch_with_no_markers_at_all():
    """The honest zero case: every row falls back, used_marker all False."""
    from prob_token.readout import anchor_positions

    ids = torch.tensor([[0, 7, 8, 9], [0, 7, 8, 10]])
    mask = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1]])
    _, position, used = anchor_positions(ids, MARKER_ID, mask, response_start=2)
    assert used.tolist() == [False, False]
    assert position.tolist() == [2, 2]


# ── the readout must not synchronise with the host ───────────────────────────
#
# anchor_positions runs once per micro-batch INSIDE the actor's forward. Every
# host-device synchronisation there -- .item(), .nonzero(), .tolist(), .cpu(),
# or a tensor tested in a Python `if` -- drains the CUDA queue and defeats
# FSDP's overlap of compute with all-gather/reduce-scatter. Measured on job
# 256535: ~7 syncs per micro-batch across ~89 micro-batches per forward took
# actor MFU to 0.069 against the baseline's 0.261, making old_log_prob, ref
# and update_actor ~3.5x slower while generation was unaffected. The fix is
# only durable if a regression fails a test rather than a 23-hour run.

class _SyncDetected(AssertionError):
    pass


def _ban_syncs(monkeypatch):
    """Make every synchronising Tensor method raise."""
    import torch as _torch

    for name in ("item", "nonzero", "tolist", "cpu", "numpy", "unique"):
        def boom(self, *a, _name=name, **k):
            raise _SyncDetected(f"Tensor.{_name}() synchronises with the host")
        monkeypatch.setattr(_torch.Tensor, name, boom, raising=False)


def test_anchor_positions_does_not_synchronise(monkeypatch):
    input_ids = torch.tensor([
        [9, 9, 7, 5, 4],   # marker (7) inside the response
        [9, 9, 5, 5, 5],   # no marker -> fallback anchor
    ])
    attention_mask = torch.ones_like(input_ids)

    _ban_syncs(monkeypatch)
    batch_index, position, used_marker = anchor_positions(
        input_ids, 7, attention_mask, response_start=2
    )
    # Nothing above raised, so the whole path stayed on device.
    assert batch_index.shape == (2,)
    assert position.shape == (2,)
    assert used_marker.shape == (2,)


def test_anchor_positions_is_unchanged_by_the_vectorisation():
    # The marker is at index 3; the anchor is the state that PREDICTS it, 2.
    # Row 1 has no marker and falls back to its last real token, 4.
    input_ids = torch.tensor([
        [9, 9, 5, 7, 4],
        [9, 9, 5, 5, 5],
    ])
    attention_mask = torch.ones_like(input_ids)
    _, position, used_marker = anchor_positions(
        input_ids, 7, attention_mask, response_start=2
    )
    assert used_marker.tolist() == [True, False]
    assert position.tolist() == [2, 4]


def test_a_marker_in_the_prompt_is_still_ignored_after_vectorisation():
    # The format instruction names the token verbatim, so a prompt occurrence
    # must not become the anchor -- it would read a word in the instructions.
    input_ids = torch.tensor([[7, 9, 5, 5, 5]])
    attention_mask = torch.ones_like(input_ids)
    _, position, used_marker = anchor_positions(
        input_ids, 7, attention_mask, response_start=2
    )
    assert used_marker.tolist() == [False]
    assert position.tolist() == [4]


def test_padding_is_still_excluded_after_vectorisation():
    # Left padding: positions are relative to the first REAL token.
    input_ids = torch.tensor([[0, 9, 9, 7, 4]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1]])
    _, position, used_marker = anchor_positions(
        input_ids, 7, attention_mask, response_start=2
    )
    assert used_marker.tolist() == [True]
    # marker absolute 3 -> relative 2 -> predicting state 1
    assert position.tolist() == [1]


def test_last_occurrence_wins_after_vectorisation():
    input_ids = torch.tensor([[9, 9, 7, 5, 7, 4]])
    attention_mask = torch.ones_like(input_ids)
    _, position, used_marker = anchor_positions(
        input_ids, 7, attention_mask, response_start=2
    )
    assert used_marker.tolist() == [True]
    assert position.tolist() == [3]   # predicts the marker at 4


def test_a_marker_less_row_anchors_on_the_tag_not_the_end():
    """The limitation the docstring used to accept.

    "marker absent -> the last real token" reads a state the head never saw.
    The state that PREDICTS the span's content is the opening tag's ">", and
    for a well-formed response that is exactly where the head was fitted --
    so a row that wrote <|prob_in|> or a decimal can still be read in
    distribution. 34% of responses needed this at three epochs.
    """
    from prob_token.readout import ANSWER_OPEN_TAG_IDS, anchor_positions

    a, b, c = ANSWER_OPEN_TAG_IDS
    M = 151669
    # row 0: native, marker at index 6 -> anchor 5 (the ">")
    # row 1: wrote the twin, so the marker id is absent; tag ">" at index 6
    TWIN = 151670
    ids = torch.tensor([
        [1, 2, 3, a, b, c, M, 9, 9],
        [1, 2, 3, a, b, c, TWIN, 9, 9],
    ])
    attn = torch.ones_like(ids)
    bi, pos, used = anchor_positions(ids, M, attn, response_start=3)
    assert used.tolist() == [True, False]
    # both land on the same position: the tag's ">"
    assert pos.tolist() == [5, 5], pos.tolist()


def test_the_closing_tag_is_not_mistaken_for_the_opening_one():
    """Both tags end in ['probability', '>'], so a two-token match would
    anchor on whichever came last -- which is the CLOSING tag, after the
    answer rather than before it."""
    from prob_token.readout import ANSWER_OPEN_TAG_IDS, anchor_positions

    a, b, c = ANSWER_OPEN_TAG_IDS
    CLOSE = 522  # '</'
    M = 151669
    ids = torch.tensor([[1, a, b, c, 7, CLOSE, b, c, 0]])
    attn = torch.ones_like(ids)
    _, pos, used = anchor_positions(ids, M, attn, response_start=0)
    assert not bool(used[0])
    assert int(pos[0]) == 3, "anchored on the closing tag"


def test_with_no_tag_at_all_it_still_falls_back_to_the_last_token():
    from prob_token.readout import anchor_positions

    ids = torch.tensor([[1, 2, 3, 4, 0, 0]])
    attn = torch.tensor([[1, 1, 1, 1, 0, 0]])
    _, pos, used = anchor_positions(ids, 151669, attn, response_start=0)
    assert not bool(used[0]) and int(pos[0]) == 3


def test_the_tag_ids_match_the_real_tokenizer():
    """Hardcoded ids are tokenizer-specific, so they are re-derived here
    rather than trusted. Skipped when the checkpoint is not staged."""
    from prob_token.readout import ANSWER_OPEN_TAG_IDS

    d = pathlib.Path("/data/lab/prob_token/models/"
                     "qwen3-8b-prob_marker-warmstart-qwen3binary-e3-hf")
    if not (d / "tokenizer.json").is_file():
        pytest.skip("checkpoint not available")
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(str(d))
    got = tk("<probability>", add_special_tokens=False)["input_ids"]
    assert tuple(got) == ANSWER_OPEN_TAG_IDS, (got, ANSWER_OPEN_TAG_IDS)
    # and the closing tag must differ in its FIRST id, which is the whole
    # reason the match is a triple
    close = tk("</probability>", add_special_tokens=False)["input_ids"]
    assert close[1:] == list(ANSWER_OPEN_TAG_IDS)[1:]
    assert close[0] != ANSWER_OPEN_TAG_IDS[0]
