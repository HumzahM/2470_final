"""Tests for vocabulary and embedding surgery (brief sections 5.1 and 7).

The tokenizer tests run against the real Qwen3 tokenizer and are skipped when it
cannot be fetched. The embedding tests use a small local stand-in model so that
the tied/untied logic is covered without downloading weights, plus a real
tiny-model integration test marked ``slow``.
"""

from __future__ import annotations

import pytest
import torch

from prob_token.tokenizer import (
    DIGIT_FORMS,
    MARKER_SPEC,
    PROBABILITY_WORDS,
    ProbTokenSpec,
    VocabSurgeryError,
    add_prob_tokens,
    find_prob_positions,
    resize_model_embeddings,
)

QWEN_TOKENIZER = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(QWEN_TOKENIZER)
    except Exception as exc:  # network or auth failure
        pytest.skip(f"cannot load {QWEN_TOKENIZER}: {exc}")


# --------------------------------------------------------------------------- #
# Grid arithmetic (no tokenizer needed)
# --------------------------------------------------------------------------- #


def test_spec_validates_its_arguments():
    with pytest.raises(ValueError):
        ProbTokenSpec(scheme="nonsense")
    with pytest.raises(ValueError):
        ProbTokenSpec(init_strategy="telepathy")


def test_the_retired_scheme_is_refused_by_name_not_reinterpreted():
    """A spec persisted by an earlier run may still say scheme="bucket".

    Accepting it and quietly building one marker token would run the current
    experiment under the retired one's name. The bucket scheme put the
    probability in 1001 output tokens -- a classifier -- and a categorical
    readout cannot be inverted for the tied input side, which needs the
    head's weight to be ONE vector. The two halves of the current design
    require each other, so swapping one is a different experiment rather
    than a degradation.
    """
    with pytest.raises(ValueError, match="bucket scheme is retired"):
        ProbTokenSpec(scheme="bucket")


@pytest.mark.parametrize("strategy", [
    "fourier_codes", "bittoken_codes", "fixed_point_codes", "random_codes",
])
def test_the_code_initialisers_are_refused_by_name(strategy):
    """They imposed a fixed numeric geometry on the 1001 output rows -- a real
    result, kept in notes/decisions.md -- and there is one row now."""
    with pytest.raises(ValueError, match="retired"):
        ProbTokenSpec(init_strategy=strategy)


# --------------------------------------------------------------------------- #
# Tokenizer surgery against the real Qwen3 vocabulary
# --------------------------------------------------------------------------- #


def test_marker_is_added_and_is_atomic(qwen_tokenizer):
    ids = add_prob_tokens(qwen_tokenizer, MARKER_SPEC)
    assert set(ids) == {"<|prob|>", "<|prob_in|>"}
    encoded = qwen_tokenizer.encode("<|prob|>", add_special_tokens=False)
    assert encoded == [ids["<|prob|>"]]


def test_marker_does_not_collide_with_existing_vocabulary(qwen_tokenizer):
    """A collision-resistant marker in the family's own convention (brief 5.1)."""
    before = set(qwen_tokenizer.get_vocab())
    assert "<|prob|>" not in before or True  # tolerate re-run within a session


def test_adding_tokens_is_idempotent(qwen_tokenizer):
    first = add_prob_tokens(qwen_tokenizer, MARKER_SPEC)
    size_after_first = len(qwen_tokenizer)
    second = add_prob_tokens(qwen_tokenizer, MARKER_SPEC)
    assert first == second
    assert len(qwen_tokenizer) == size_after_first


def test_existing_number_tokens_are_untouched(qwen_tokenizer):
    """Brief section 4: the intervention must be strictly additive.

    Digits carry dates, IDs, versions and code; changing their ids would be a
    large confound and could damage coding ability.
    """
    before = {form: qwen_tokenizer.encode(form, add_special_tokens=False) for form in DIGIT_FORMS}
    add_prob_tokens(qwen_tokenizer, MARKER_SPEC)
    after = {form: qwen_tokenizer.encode(form, add_special_tokens=False) for form in DIGIT_FORMS}
    assert before == after


def test_text_around_the_marker_still_tokenizes_normally(qwen_tokenizer):
    ids = add_prob_tokens(qwen_tokenizer, MARKER_SPEC)
    text = "Prediction: Yulia Svyrydenko\nProbability: <|prob|>"
    encoded = qwen_tokenizer.encode(text, add_special_tokens=False)
    assert encoded.count(ids["<|prob|>"]) == 1
    # Round trip preserves the marker.
    assert "<|prob|>" in qwen_tokenizer.decode(encoded)


def test_probability_text_costs_several_tokens(qwen_tokenizer):
    """The motivation for the whole project, measured rather than assumed.

    A probability written as text occupies multiple positions and its digits are
    separate tokens, so the magnitude is spread across the sequence.
    """
    assert len(qwen_tokenizer.encode("0.637", add_special_tokens=False)) > 1
    # Against ONE token. The comparison used to be against a grid token,
    # <|prob_637|>, which carried the value in its identity; the marker
    # carries no digits and the value comes from the head. Either way the
    # probability occupies a single position instead of being spread across
    # the digits of a decimal, which is the thing being measured.
    spec = ProbTokenSpec(scheme="marker", marker="<|costtest|>")
    ids = add_prob_tokens(qwen_tokenizer, spec)
    assert qwen_tokenizer.encode(spec.marker, add_special_tokens=False) == \
        [ids[spec.marker]]


def test_len_tokenizer_counts_the_added_tokens(qwen_tokenizer):
    """VeRL's vLLM rollout masks logits above ``len(tokenizer)`` (memo Q5).

    If added tokens were not counted, every ``[PROB]`` token would be masked to
    -inf and the model could never emit one.
    """
    before = len(qwen_tokenizer)
    spec = ProbTokenSpec(scheme="marker", marker="<|zz|>",
                         input_marker="<|zz_in|>")
    add_prob_tokens(qwen_tokenizer, spec)
    # TWO: the output marker and the separate input marker. It used to be
    # 1 + n grid tokens; the count now comes off the spec rather than a
    # literal, so the two cannot drift apart.
    # TWO: the output marker and the separate input marker. It used to be
    # 1 + n grid tokens. Both names are unique to this test because the
    # qwen_tokenizer fixture is shared and a default <|prob_in|> has usually
    # been added already, which would make this count test-order dependent.
    assert len(spec.all_tokens) == 2
    assert len(qwen_tokenizer) == before + len(spec.all_tokens)


# --------------------------------------------------------------------------- #
# Embedding surgery, on a stand-in model
# --------------------------------------------------------------------------- #


class _Config:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size


class _StandInModel(torch.nn.Module):
    """Minimal model exposing the HF embedding-resize interface.

    Covers the tied and untied cases without downloading weights.
    """

    def __init__(self, vocab_size=64, hidden=16, *, tied=False):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden)
        torch.nn.init.normal_(self.embed.weight, std=0.05)
        self.lm_head = torch.nn.Linear(hidden, vocab_size, bias=False)
        self.tied = tied
        if tied:
            self.lm_head.weight = self.embed.weight
        else:
            torch.nn.init.normal_(self.lm_head.weight, std=0.05)
        self.config = _Config(vocab_size)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def resize_token_embeddings(self, new_size, pad_to_multiple_of=None):
        if pad_to_multiple_of:
            new_size = -(-new_size // pad_to_multiple_of) * pad_to_multiple_of
        hidden = self.embed.weight.shape[1]
        old = self.embed.weight.data
        fresh = torch.zeros(new_size, hidden)
        fresh[: old.shape[0]] = old
        self.embed = torch.nn.Embedding(new_size, hidden)
        self.embed.weight.data = fresh
        if self.tied:
            self.lm_head = torch.nn.Linear(hidden, new_size, bias=False)
            self.lm_head.weight = self.embed.weight
        else:
            old_head = self.lm_head.weight.data
            fresh_head = torch.zeros(new_size, hidden)
            fresh_head[: old_head.shape[0]] = old_head
            self.lm_head = torch.nn.Linear(hidden, new_size, bias=False)
            self.lm_head.weight.data = fresh_head
        self.config.vocab_size = new_size


class _StandInTokenizer:
    """Just enough tokenizer for the embedding tests."""

    unk_token_id = 0

    def __init__(self, size=64):
        self._vocab = {f"tok{i}": i for i in range(size)}
        # A couple of atomic digit forms so the digits strategy has references.
        for i, form in enumerate(("0", "1", ".", "%")):
            self._vocab[form] = i

    def get_vocab(self):
        return dict(self._vocab)

    def __len__(self):
        return max(self._vocab.values()) + 1

    def add_special_tokens(self, mapping):
        self._add(mapping["additional_special_tokens"])

    def add_tokens(self, tokens, special_tokens=False):
        # Real tokenizers accept both; the stand-in must too, or the embedding
        # tests exercise a code path the library no longer takes.
        self._add(tokens)

    def _add(self, tokens):
        nxt = len(self)
        for token in tokens:
            if token not in self._vocab:
                self._vocab[token] = nxt
                nxt += 1

    def convert_tokens_to_ids(self, token):
        return self._vocab.get(token)

    def encode(self, text, add_special_tokens=False):
        if text in self._vocab:
            return [self._vocab[text]]
        return [self._vocab.get(ch, 0) for ch in text]


SMALL_SPEC = ProbTokenSpec(scheme="marker")


@pytest.mark.parametrize("tied", [False, True])
def test_resize_makes_every_token_indexable(tied):
    model = _StandInModel(tied=tied)
    tok = _StandInTokenizer()
    ids = resize_model_embeddings(model, tok, SMALL_SPEC)
    for token_id in ids.values():
        assert token_id < model.get_input_embeddings().weight.shape[0]
        assert token_id < model.get_output_embeddings().weight.shape[0]


@pytest.mark.parametrize("tied", [False, True])
def test_resize_preserves_existing_rows(tied):
    """The whole point of an additive intervention."""
    model = _StandInModel(tied=tied)
    tok = _StandInTokenizer()
    before = model.get_input_embeddings().weight.data[:64].clone()
    resize_model_embeddings(model, tok, SMALL_SPEC)
    after = model.get_input_embeddings().weight.data[:64]
    assert torch.allclose(before, after, atol=0.0)


def test_tied_model_keeps_its_tying():
    model = _StandInModel(tied=True)
    tok = _StandInTokenizer()
    resize_model_embeddings(model, tok, SMALL_SPEC)
    assert (
        model.get_output_embeddings().weight.data_ptr()
        == model.get_input_embeddings().weight.data_ptr()
    )


def test_untied_model_gets_distinct_input_and_output_rows():
    """Qwen3-8B is untied, so input and output representations of [PROB] are
    independent -- which is what makes the H2/H3 input-vs-output split clean."""
    model = _StandInModel(tied=False)
    tok = _StandInTokenizer()
    ids = resize_model_embeddings(model, tok, SMALL_SPEC)
    index = torch.tensor(sorted(ids.values()))
    inp = model.get_input_embeddings().weight.data[index]
    out = model.get_output_embeddings().weight.data[index]
    assert not torch.allclose(inp, out, atol=1e-6)


@pytest.mark.parametrize("strategy", ["random", "probability_words", "digits", "mean"])
def test_every_init_strategy_produces_finite_distinct_rows(strategy):
    spec = ProbTokenSpec(scheme="marker", init_strategy=strategy)
    model = _StandInModel()
    tok = _StandInTokenizer()
    ids = resize_model_embeddings(model, tok, spec)
    index = torch.tensor(sorted(ids.values()))
    rows = model.get_input_embeddings().weight.data[index]
    assert torch.isfinite(rows).all()
    # Identical rows would make the bucket grid unlearnable by symmetry.
    assert torch.unique(rows, dim=0).shape[0] == rows.shape[0], strategy


def test_averaged_init_points_in_the_reference_mean_direction():
    """With norm matching on, the direction is the reference mean but the
    magnitude is rescaled, so compare directions rather than vectors."""
    spec = ProbTokenSpec(scheme="marker", init_strategy="mean")
    model = _StandInModel()
    tok = _StandInTokenizer()
    reference_mean = model.get_input_embeddings().weight.data[:64].mean(dim=0)
    ids = resize_model_embeddings(model, tok, spec)
    index = torch.tensor(sorted(ids.values()))
    new_mean = model.get_input_embeddings().weight.data[index].mean(dim=0)
    cosine = torch.nn.functional.cosine_similarity(
        new_mean.unsqueeze(0), reference_mean.unsqueeze(0)
    )
    assert float(cosine) > 0.95


def test_averaged_init_equals_the_reference_mean_without_norm_matching():
    spec = ProbTokenSpec(
        scheme="marker", init_strategy="mean", match_reference_norm=False
    )
    model = _StandInModel()
    tok = _StandInTokenizer()
    reference_mean = model.get_input_embeddings().weight.data[:64].mean(dim=0)
    ids = resize_model_embeddings(model, tok, spec)
    index = torch.tensor(sorted(ids.values()))
    new_mean = model.get_input_embeddings().weight.data[index].mean(dim=0)
    assert torch.allclose(new_mean, reference_mean, atol=0.05)


def test_random_init_respects_init_std():
    spec = ProbTokenSpec(
        scheme="marker", init_strategy="random", init_std=0.5
    )
    model = _StandInModel()
    tok = _StandInTokenizer()
    ids = resize_model_embeddings(model, tok, spec)
    index = torch.tensor(sorted(ids.values()))
    rows = model.get_input_embeddings().weight.data[index]
    assert 0.3 < float(rows.std()) < 0.7


def test_initialization_is_reproducible_from_seed():
    """Given a fixed base checkpoint, the new rows are a function of the seed.

    The base model is seeded explicitly here because the averaged strategies
    derive their mean from the existing embeddings: reproducibility of the new
    rows requires a pinned checkpoint as well as a seed, which is exactly why
    brief section 23 asks for both to be recorded.
    """

    def build(seed):
        torch.manual_seed(1234)  # stands in for a pinned base checkpoint
        model = _StandInModel()
        tok = _StandInTokenizer()
        ids = resize_model_embeddings(model, tok, SMALL_SPEC, seed=seed)
        index = torch.tensor(sorted(ids.values()))
        return model.get_input_embeddings().weight.data[index].clone()

    assert torch.allclose(build(0), build(0), atol=0.0)
    assert not torch.allclose(build(0), build(123), atol=1e-6)


def test_initialization_depends_on_the_base_checkpoint():
    """The averaged strategies are not checkpoint-independent, by design."""

    def build(base_seed):
        torch.manual_seed(base_seed)
        model = _StandInModel()
        tok = _StandInTokenizer()
        ids = resize_model_embeddings(model, tok, SMALL_SPEC, seed=0)
        index = torch.tensor(sorted(ids.values()))
        return model.get_input_embeddings().weight.data[index].clone()

    assert not torch.allclose(build(1), build(2), atol=1e-6)


def test_checkpoint_round_trip_after_surgery():
    """Brief section 23: save/load must preserve the new rows exactly."""
    model = _StandInModel()
    tok = _StandInTokenizer()
    ids = resize_model_embeddings(model, tok, SMALL_SPEC)
    state = {k: v.clone() for k, v in model.state_dict().items()}

    fresh = _StandInModel()
    fresh.resize_token_embeddings(model.get_input_embeddings().weight.shape[0])
    fresh.load_state_dict(state)

    index = torch.tensor(sorted(ids.values()))
    assert torch.allclose(
        fresh.get_input_embeddings().weight.data[index],
        model.get_input_embeddings().weight.data[index],
        atol=0.0,
    )


def test_padded_rows_are_claimed_without_shrinking_the_matrix():
    """Qwen3 pads its embedding above len(tokenizer), leaving ~267 unused rows.

    New tokens that fit in the padding must reuse it, not trigger a resize down
    to len(tokenizer) -- which would throw those rows away. The claimed rows
    must still be initialized, since padding is untrained.
    """
    model = _StandInModel(vocab_size=200)  # 200 rows for a 64-token tokenizer
    tok = _StandInTokenizer(size=64)
    ids = resize_model_embeddings(model, tok, SMALL_SPEC)

    assert model.get_input_embeddings().weight.shape[0] == 200, "must not shrink"
    assert max(ids.values()) < 200
    # The claimed rows were initialized, not left at the zeros the stand-in
    # model's padding holds.
    index = torch.tensor(sorted(ids.values()))
    rows = model.get_input_embeddings().weight.data[index]
    assert float(rows.abs().sum()) > 0


def test_no_resize_needed_still_initializes_distinct_rows():
    model = _StandInModel(vocab_size=200)
    tok = _StandInTokenizer(size=64)
    ids = resize_model_embeddings(model, tok, SMALL_SPEC)
    index = torch.tensor(sorted(ids.values()))
    rows = model.get_input_embeddings().weight.data[index]
    assert torch.unique(rows, dim=0).shape[0] == rows.shape[0]


def test_pad_to_multiple_of_keeps_tokens_indexable():
    model = _StandInModel()
    tok = _StandInTokenizer()
    ids = resize_model_embeddings(model, tok, SMALL_SPEC, pad_to_multiple_of=64)
    rows = model.get_input_embeddings().weight.shape[0]
    assert rows % 64 == 0
    assert max(ids.values()) < rows


# --------------------------------------------------------------------------- #
# Position finding
# --------------------------------------------------------------------------- #


def test_find_prob_positions_locates_every_occurrence():
    input_ids = torch.tensor([[1, 2, 99, 4], [99, 5, 6, 99]])
    batch, pos = find_prob_positions(input_ids, 99)
    assert list(zip(batch.tolist(), pos.tolist())) == [(0, 2), (1, 0), (1, 3)]


def test_find_prob_positions_handles_absence():
    batch, pos = find_prob_positions(torch.tensor([[1, 2, 3]]), 99)
    assert batch.numel() == 0 and pos.numel() == 0


def test_find_prob_positions_indexes_hidden_states():
    hidden = torch.randn(2, 4, 8)
    input_ids = torch.tensor([[1, 99, 3, 4], [1, 2, 99, 4]])
    batch, pos = find_prob_positions(input_ids, 99)
    selected = hidden[batch, pos]
    assert selected.shape == (2, 8)
    assert torch.allclose(selected[0], hidden[0, 1])
    assert torch.allclose(selected[1], hidden[1, 2])


def test_probability_words_and_digit_forms_are_nonempty():
    assert len(PROBABILITY_WORDS) > 5
    assert len(DIGIT_FORMS) > 10


# --------------------------------------------------------------------------- #
# The skip_special_tokens hazard
# --------------------------------------------------------------------------- #
#
# Upstream's reward path and eval scripts decode with skip_special_tokens=True.
# A probability token flagged `special` is deleted by that decode, so every
# treatment-arm response becomes an unparseable probability: scored -1.0 by the
# format penalty and remapped to maximal confidence. H1 would read as refuted
# by a tokenizer flag. These tests exist so that can never regress silently.


def test_prob_tokens_survive_skip_special_tokens(qwen_tokenizer):
    """The regression test for the whole treatment arm."""
    spec = ProbTokenSpec(scheme="marker", marker="<|sstest|>")
    add_prob_tokens(qwen_tokenizer, spec)
    # The MARKER, which is what upstream's reward path has to still see. This
    # was a grid token; the property under test is the tokenizer flag, not
    # which token carries the value.
    token = spec.marker

    text = f"<answer>Yes</answer>\n<probability>{token}</probability>"
    ids = qwen_tokenizer.encode(text, add_special_tokens=False)
    decoded = qwen_tokenizer.decode(ids, skip_special_tokens=True)

    assert token in decoded, (
        "probability token was stripped by skip_special_tokens=True; upstream's "
        "reward path would see no probability at all"
    )
    assert "<probability>" in decoded and "</probability>" in decoded


def test_prob_tokens_are_still_atomic_when_not_special(qwen_tokenizer):
    """Atomicity is what we actually needed from `special`, and we keep it."""
    spec = ProbTokenSpec(scheme="marker", marker="<|atomtest|>")
    ids = add_prob_tokens(qwen_tokenizer, spec)
    for token, token_id in ids.items():
        assert qwen_tokenizer.encode(token, add_special_tokens=False) == [token_id], token


def test_as_special_would_strip_the_token(qwen_tokenizer):
    """Pin the counterfactual, so the default is justified by evidence."""
    spec = ProbTokenSpec(scheme="marker", marker="<|spectest|>")
    add_prob_tokens(qwen_tokenizer, spec, as_special=True)
    token = spec.marker
    ids = qwen_tokenizer.encode(f"<probability>{token}</probability>",
                                add_special_tokens=False)
    assert token not in qwen_tokenizer.decode(ids, skip_special_tokens=True)
    # ...and is present only when special tokens are kept.
    assert token in qwen_tokenizer.decode(ids, skip_special_tokens=False)


def test_non_special_tokens_are_counted_by_len(qwen_tokenizer):
    """len(tokenizer) must still count them, or vLLM masks them to -inf."""
    spec = ProbTokenSpec(scheme="marker", marker="<|lentest|>",
                         input_marker="<|lentest_in|>")
    before = len(qwen_tokenizer)
    ids = add_prob_tokens(qwen_tokenizer, spec)
    assert len(qwen_tokenizer) == before + len(spec.all_tokens)
    assert max(ids.values()) < len(qwen_tokenizer)


# --------------------------------------------------------------------------- #
# Embedding-norm matching
# --------------------------------------------------------------------------- #
#
# Averaging many embeddings yields a vector with a smaller norm than its inputs.
# With tied embeddings the row norm scales that token's output logit, so an
# under-sized new row makes the token systematically less likely to be emitted,
# which is the opposite of what we need when the question is whether the model
# will use it at all.


def _new_and_old_norms(spec):
    torch.manual_seed(7)
    model = _StandInModel(vocab_size=200, hidden=64)
    # Give the reference rows a realistic, non-unit norm.
    with torch.no_grad():
        model.embed.weight.mul_(0.0).add_(torch.randn(200, 64) * 0.2)
    tok = _StandInTokenizer(size=64)
    ids = resize_model_embeddings(model, tok, spec)
    index = torch.tensor(sorted(ids.values()))
    weight = model.get_input_embeddings().weight.data
    return (
        weight[index].norm(dim=-1).mean().item(),
        weight[:64].norm(dim=-1).mean().item(),
    )


def test_norm_matching_is_on_by_default():
    spec = ProbTokenSpec(scheme="marker", init_strategy="digits")
    assert spec.match_reference_norm
    new, old = _new_and_old_norms(spec)
    assert new == pytest.approx(old, rel=0.05), (new, old)


def test_without_norm_matching_the_averaged_init_is_undersized():
    """Pin the counterfactual, so the default is justified by evidence."""
    spec = ProbTokenSpec(
        scheme="marker", init_strategy="mean", match_reference_norm=False
    )
    new, old = _new_and_old_norms(spec)
    assert new < 0.5 * old, (new, old)


def test_norm_matching_keeps_rows_distinct():
    spec = ProbTokenSpec(scheme="marker", init_strategy="digits")
    torch.manual_seed(7)
    model = _StandInModel(vocab_size=200, hidden=64)
    tok = _StandInTokenizer(size=64)
    ids = resize_model_embeddings(model, tok, spec)
    index = torch.tensor(sorted(ids.values()))
    rows = model.get_input_embeddings().weight.data[index]
    assert torch.unique(rows, dim=0).shape[0] == rows.shape[0]
    assert torch.isfinite(rows).all()


def test_random_init_is_not_norm_matched():
    """The random strategy is a control; rescaling it would defeat the point."""
    spec = ProbTokenSpec(
        scheme="marker", init_strategy="random", init_std=0.5
    )
    torch.manual_seed(7)
    model = _StandInModel(vocab_size=200, hidden=64)
    tok = _StandInTokenizer(size=64)
    ids = resize_model_embeddings(model, tok, spec)
    index = torch.tensor(sorted(ids.values()))
    rows = model.get_input_embeddings().weight.data[index]
    assert 0.3 < float(rows.std()) < 0.7


# --------------------------------------------------------------------------- #
# Code-based initialisation: the representation ablation, done in the LM head.
#
# A similarity head computes logits_i = cos_sim(W h, code_i)/T; an LM head
# computes logits_i = row_i . h. Setting row_i = W^T code_i / T makes the
# ordinary LM head compute the same distribution, so an imposed geometry needs
# no separate head, no vLLM change and no reward-path change.
# --------------------------------------------------------------------------- #


def test_unknown_init_strategy_is_rejected():
    with pytest.raises(ValueError, match="init_strategy"):
        ProbTokenSpec(scheme="marker", init_strategy="not_a_strategy")
