"""Vocabulary surgery for the native probability channel (brief sections 5.1 and 7).

ONE SCHEME: ``marker``. A single special token, ``<|prob|>``, whose scalar
comes from a continuous head reading the hidden state at that position (brief
section 5.2), with the plumbing described in
``notes/milestone1_baseline_memo.md`` Q5. The input side uses the same token's
embedding, as the minimum-norm preimage of the head's linear map.

The retired alternative was ``bucket``: 1001 special tokens
``<|prob_0|> … <|prob_1000|>`` emitted by the model's ordinary LM head, which
made the probability a 1001-way classification. Decision D1 made it the first
experiment and ``notes/decisions.md`` keeps that record; it is gone from the
code, along with the ``*_codes`` initialisers that existed only to impose a
numeric geometry on those 1001 output rows. A categorical readout also cannot
be inverted for the input side -- the tie needs the head's weight to be ONE
vector -- so the two halves of the current design require each other.

The module deliberately **does not remove or randomize existing number tokens**
(brief section 4). Digits carry dates, IDs, versions, code and citations; the
main intervention is strictly additive.

Initialization strategies for the new embeddings follow brief section 7, and the
helpers here are written to be checkpoint-safe: after
:func:`add_prob_tokens` and :func:`resize_model_embeddings`, a save/load round
trip reproduces the model exactly, including for tied-embedding models.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch

__all__ = [
    "ProbTokenSpec",
    "MARKER_SPEC",
    "add_prob_tokens",
    "resize_model_embeddings",
    "find_prob_positions",
    "VocabSurgeryError",
]

from prob_token.canonicalize import EPS


class VocabSurgeryError(RuntimeError):
    """Raised when vocabulary or embedding surgery would leave the model inconsistent."""


@dataclass(frozen=True)
class ProbTokenSpec:
    """Which tokens to add and how to initialize them.

    Attributes
    ----------
    scheme:
        ``"marker"``, the only one. Kept as a field so a serialised spec from
        a previous run still loads and is rejected explicitly rather than
        silently reinterpreted.
    marker:
        The single typed-probability token. Carries input probabilities too
        (``e(p) = e_PROB + P f(p)``, brief section 6.1).
    init_strategy:
        One of ``"random"``, ``"probability_words"``, ``"digits"``, ``"mean"``
        -- how the ONE new row is seeded. See brief section 7 and
        :func:`resize_model_embeddings`.

        The ``*_codes`` strategies are retired with the bucket scheme they
        served. They imposed a fixed numeric geometry on the 1001 output rows
        (``row_i = W^T code_i / T`` makes an ordinary LM head compute what a
        cosine-similarity head would, verified to 3.5e-6), which was a real
        result and is kept in ``notes/decisions.md``. It needs 1001 rows to
        impose a geometry ON, and there is one row now.
    init_std:
        Standard deviation for ``"random"``, and for the jitter added to the
        averaged strategies so that the new rows are not exactly identical.
    match_reference_norm:
        Rescale the new rows to the mean norm of the reference rows. On by
        default, and it matters: averaging embeddings shrinks the norm (0.60 vs
        0.93 measured on Qwen3 digit embeddings), and with tied embeddings the
        row norm scales that token's output logit -- so an under-sized row makes
        the new tokens systematically less likely to be emitted.
    """

    scheme: str = "marker"
    marker: str = "<|prob|>"
    #: The INPUT marker, where a probability is read IN rather than out.
    #:
    #: Brief section 6.1 uses one token for both roles, additively:
    #: e(p) = e_PROB + P f(p). That works, but it forces every consumer to
    #: separate the roles by POSITION -- inject only at prompt markers, read
    #: only at the completion's -- and positional logic is where this project
    #: has lost the most time. Two ids make the roles unmistakable: the
    #: injector keys on input_marker, the readout keys on marker, and neither
    #: can touch the other's position by arithmetic error.
    #:
    #: Set to None to use one token for both, which restores the brief's form.
    input_marker: str | None = "<|prob_in|>"
    init_strategy: str = "digits"
    init_std: float = 0.02
    match_reference_norm: bool = True

    def __post_init__(self):
        # EXPLICIT, not a silent reinterpretation. A spec persisted by an
        # earlier run may still say scheme="bucket" or carry a "*_codes"
        # init_strategy, and both named a 1001-way categorical readout that no
        # longer exists. Accepting either and quietly building one marker
        # token instead would run the wrong experiment under the right name.
        if self.scheme == "bucket":
            raise ValueError(
                "the bucket scheme is retired: it put the probability in 1001 "
                "output tokens, which is a classifier and cannot be inverted "
                "for the tied input side. Use scheme='marker'."
            )
        if self.scheme != "marker":
            raise ValueError(f"scheme must be 'marker', got {self.scheme!r}")
        if self.init_strategy.endswith("_codes"):
            raise ValueError(
                f"init_strategy {self.init_strategy!r} is retired: the code "
                "initialisers imposed a numeric geometry on the retired "
                "bucket scheme's 1001 output rows, and there are no such rows."
            )
        if self.init_strategy not in (
            "random", "probability_words", "digits", "mean",
        ):
            raise ValueError(f"unknown init_strategy {self.init_strategy!r}")

    @property
    def input_tokens(self) -> list[str]:
        """The input marker, when it is a separate token from the output one."""
        if not self.input_marker or self.input_marker == self.marker:
            return []
        return [self.input_marker]

    @property
    def all_tokens(self) -> list[str]:
        return [self.marker, *self.input_tokens]


#: One marker token, continuous head. Brief section 5.
MARKER_SPEC = ProbTokenSpec(scheme="marker")

# --------------------------------------------------------------------------- #
# Tokenizer surgery
# --------------------------------------------------------------------------- #


def add_prob_tokens(
    tokenizer, spec: ProbTokenSpec = MARKER_SPEC, *, as_special: bool = False
) -> dict[str, int]:
    """Add the spec's tokens to ``tokenizer`` as atomic, **non-special** tokens.

    Added tokens are matched atomically by the tokenizer whether or not they are
    flagged special, so we get the property that matters -- never split by BPE
    merges -- either way. And ``len(tokenizer)`` counts them either way, which
    is what keeps VeRL's vLLM rollout from masking them to ``-inf`` (memo Q5).

    ``as_special=False`` is the default, and this is not a stylistic choice.
    Upstream's reward path decodes responses with
    ``skip_special_tokens=True`` (``verl/trainer/verifier.py`` line 458/460),
    and ``custom_eval_scripts`` do the same. A **special** probability token is
    therefore *silently deleted* from the string before anything parses it:

        special:      "<probability><|prob_637|></probability>"
                   -> "<probability></probability>"          <- probability gone
        non-special:  "<probability><|prob_637|></probability>"
                   -> "<probability><|prob_637|></probability>"

    Verified against the real Qwen3 tokenizer. With ``as_special=True`` every
    response in the treatment arm would be an unparseable probability, scored
    ``-1.0`` by upstream's format penalty and remapped to maximal confidence --
    i.e. H1 would read as catastrophically refuted by a tokenizer flag.

    ``as_special=True`` is kept only for the marker scheme in settings where the
    marker must not survive into text at all.

    Idempotent: calling twice adds nothing the second time and returns the same
    ids.

    Returns
    -------
    Mapping from token string to id, for every token in the spec.
    """
    existing = set(tokenizer.get_vocab())
    missing = [tok for tok in spec.all_tokens if tok not in existing]
    if missing:
        if as_special:
            tokenizer.add_special_tokens({"additional_special_tokens": missing})
        else:
            tokenizer.add_tokens(missing, special_tokens=False)

    ids = {}
    for token in spec.all_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == tokenizer.unk_token_id:
            raise VocabSurgeryError(f"failed to add {token!r} to the tokenizer")
        ids[token] = token_id

    # Each added token must be atomic, or a probability would be spread over
    # several positions and there would be no single hidden state to read.
    for token in spec.all_tokens[: min(4, len(spec.all_tokens))]:
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if len(encoded) != 1:
            raise VocabSurgeryError(
                f"{token!r} did not tokenize atomically: {encoded}. "
                "Pick a marker that does not collide with existing merges."
            )
    return ids


def find_prob_positions(
    input_ids: torch.Tensor, prob_token_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Locate ``prob_token_id`` in a batch of sequences.

    Returns ``(batch_indices, position_indices)``, suitable for advanced
    indexing into a ``(batch, seq, hidden)`` hidden-state tensor.

    Note the off-by-one that matters for the output side: the hidden state
    *responsible for predicting* the token at position ``t`` is at position
    ``t - 1``. Callers reading a head must shift accordingly; this function
    returns the positions of the tokens themselves.
    """
    mask = input_ids == prob_token_id
    return mask.nonzero(as_tuple=True)


# --------------------------------------------------------------------------- #
# Embedding surgery
# --------------------------------------------------------------------------- #

#: Token surface forms whose embeddings carry probability-ish meaning. Used by
#: the ``probability_words`` init strategy (brief section 7, option 2).
PROBABILITY_WORDS = (
    "probability", " probability", "chance", " chance", "likelihood", " likelihood",
    "odds", " odds", "confidence", " confidence", "percent", " percent", "%",
)

#: Digit, decimal and percent surface forms. Used by the ``digits`` strategy
#: (brief section 7, option 3) -- the default, on the reasoning that the new
#: token's job is to occupy the same slot a decimal number used to.
DIGIT_FORMS = tuple(str(d) for d in range(10)) + (".", "0.", "%", " 0", " 1")


def _token_ids_for(tokenizer, surface_forms: Iterable[str]) -> list[int]:
    """Ids of single-token surface forms, skipping any that do not tokenize atomically."""
    ids: list[int] = []
    for form in surface_forms:
        encoded = tokenizer.encode(form, add_special_tokens=False)
        if len(encoded) == 1:
            ids.append(encoded[0])
    return ids


def _reference_rows(
    weight: torch.Tensor, tokenizer, spec: ProbTokenSpec, original_vocab_size: int
) -> torch.Tensor:
    """The rows whose mean seeds the new embeddings, per the init strategy."""
    if spec.init_strategy == "mean":
        return weight[:original_vocab_size]

    forms = (
        PROBABILITY_WORDS if spec.init_strategy == "probability_words" else DIGIT_FORMS
    )
    ids = [i for i in _token_ids_for(tokenizer, forms) if i < original_vocab_size]
    if not ids:
        # Fall back to the full-vocabulary mean rather than leaving the new rows
        # at whatever resize_token_embeddings happened to put there.
        return weight[:original_vocab_size]
    return weight[torch.tensor(ids, device=weight.device)]



def _init_new_rows(
    weight: torch.Tensor,
    tokenizer,
    spec: ProbTokenSpec,
    original_vocab_size: int,
    new_ids: Sequence[int],
    generator: torch.Generator | None,
) -> None:
    """Initialize ``weight[new_ids]`` in place."""
    if not new_ids:
        return
    index = torch.tensor(sorted(new_ids), device=weight.device)
    dtype = weight.dtype

    if spec.init_strategy == "random":
        noise = torch.randn(
            (len(index), weight.shape[1]), generator=generator, dtype=torch.float32
        )
        with torch.no_grad():
            weight[index] = (noise * spec.init_std).to(dtype).to(weight.device)
        return

    rows = _reference_rows(weight, tokenizer, spec, original_vocab_size).float()
    mean = rows.mean(dim=0, keepdim=True)
    # A little jitter so the new rows are not exactly identical; identical
    # rows give identical logits and identical gradients.
    jitter = torch.randn(
        (len(index), weight.shape[1]), generator=generator, dtype=torch.float32
    ) * (spec.init_std * rows.std().clamp(min=1e-6))
    new = mean + jitter

    if spec.match_reference_norm:
        # Averaging many embeddings produces a vector with a SMALLER norm than
        # its inputs, because their directions partially cancel: measured on
        # Qwen3, the digit-mean init gave rows of norm 0.60 against 0.93 for
        # real tokens. In a tied-embedding model the row norm directly scales
        # that token's output logit, so an under-sized row makes the new tokens
        # systematically less likely to be emitted -- the opposite of what we
        # want when the whole question is whether the model will use them.
        # Rescale to the reference mean norm so the new tokens start neither
        # favoured nor disfavoured.
        target = rows.norm(dim=-1).mean()
        current = new.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        new = new * (target / current)

    with torch.no_grad():
        weight[index] = new.to(dtype).to(weight.device)


def resize_model_embeddings(
    model,
    tokenizer,
    spec: ProbTokenSpec = MARKER_SPEC,
    *,
    original_vocab_size: int | None = None,
    seed: int | None = 0,
    pad_to_multiple_of: int | None = None,
) -> dict[str, int]:
    """Resize the model's embeddings for the spec's tokens and initialize them.

    Handles both tied and untied embeddings. Qwen3-8B has
    ``tie_word_embeddings: false`` so input and output matrices are separate and
    both are initialized; the smaller Qwen3 models tie them, in which case there
    is one matrix and writing it twice would double the jitter -- so the output
    matrix is only touched when it is genuinely a distinct tensor.

    Parameters
    ----------
    Growing the matrices is *not* always necessary. Qwen3 pads its embedding
    above ``len(tokenizer)`` -- 151936 rows for 151669 tokens -- so there are
    around 267 unused rows. The marker scheme and a small bucket grid fit in
    those; a 1001-bucket grid does not and triggers a real resize. Either way
    the claimed rows are initialized, because padded rows are untrained and
    would otherwise leave the new tokens at whatever the checkpoint happened to
    store there.

    Parameters
    ----------
    original_vocab_size:
        Upper bound on the rows treated as real, trained embeddings when
        averaging for the init strategies. Defaults to
        ``min(len(tokenizer) before adding, embedding rows)``, which excludes
        both padding and the new tokens.
    seed:
        Makes initialization reproducible. ``None`` uses global RNG state.
    pad_to_multiple_of:
        Forwarded to ``resize_token_embeddings``. Useful for tensor-core
        alignment, but note that padding rows are *not* reachable tokens and
        must stay at whatever the resize produced.

    Returns
    -------
    Mapping from token string to id.
    """
    input_embeddings = model.get_input_embeddings()
    if input_embeddings is None:
        raise VocabSurgeryError("model has no input embeddings")

    rows_before = input_embeddings.weight.shape[0]

    # The ids that are *new* are those at or above the tokenizer's length before
    # the tokens were added -- not above the embedding row count. Qwen3 pads its
    # embedding well above len(tokenizer) (151936 rows for 151669 tokens), so
    # new ids can land inside existing-but-unused padded rows.
    tokens_before = len(tokenizer)
    ids = add_prob_tokens(tokenizer, spec)
    new_ids = [i for i in ids.values() if i >= tokens_before]

    # Reference rows for the averaged init strategies: real, trained embeddings
    # only, which means staying below both the old tokenizer length and the
    # embedding height.
    if original_vocab_size is None:
        original_vocab_size = min(tokens_before, rows_before)
    reference_limit = min(original_vocab_size, rows_before)

    target = len(tokenizer)
    if target > rows_before:
        # Genuinely out of room: grow the matrices.
        model.resize_token_embeddings(target, pad_to_multiple_of=pad_to_multiple_of)
    elif pad_to_multiple_of and rows_before % pad_to_multiple_of:
        model.resize_token_embeddings(rows_before, pad_to_multiple_of=pad_to_multiple_of)
    # Otherwise the model's padded rows already accommodate every new id, and
    # resizing down would discard them. We only initialize the rows we claimed.

    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)

    original_vocab_size = reference_limit

    input_embeddings = model.get_input_embeddings()
    _init_new_rows(
        input_embeddings.weight, tokenizer, spec, original_vocab_size, new_ids, generator
    )

    output_embeddings = model.get_output_embeddings()
    tied = output_embeddings is not None and (
        output_embeddings.weight.data_ptr() == input_embeddings.weight.data_ptr()
    )
    if output_embeddings is not None and not tied:
        # Fresh generator so the output rows get their own jitter rather than
        # mirroring the input rows exactly.
        out_generator = None
        if seed is not None:
            out_generator = torch.Generator().manual_seed(seed + 1)
        _init_new_rows(
            output_embeddings.weight,
            tokenizer,
            spec,
            original_vocab_size,
            new_ids,
            out_generator,
        )

    _assert_consistent(model, tokenizer)
    return ids


def _assert_consistent(model, tokenizer) -> None:
    """Fail loudly on the inconsistencies that cause silent training failures."""
    n_tokens = len(tokenizer)
    embed_rows = model.get_input_embeddings().weight.shape[0]
    if embed_rows < n_tokens:
        raise VocabSurgeryError(
            f"embedding has {embed_rows} rows but tokenizer has {n_tokens} tokens; "
            "the highest token ids would index out of bounds"
        )

    output_embeddings = model.get_output_embeddings()
    if output_embeddings is not None and output_embeddings.weight.shape[0] < n_tokens:
        raise VocabSurgeryError(
            f"LM head has {output_embeddings.weight.shape[0]} rows but tokenizer has "
            f"{n_tokens} tokens; added tokens could never be emitted"
        )

    config_vocab = getattr(model.config, "vocab_size", None)
    if config_vocab is not None and config_vocab < n_tokens:
        raise VocabSurgeryError(
            f"config.vocab_size ({config_vocab}) is below len(tokenizer) ({n_tokens}). "
            "VeRL's vLLM rollout masks logits above len(tokenizer), and other code "
            "trusts config.vocab_size; these must agree before training."
        )
