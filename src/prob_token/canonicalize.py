"""Stage-1 deterministic probability-expression detection and canonicalization.

See brief section 6.0. This module decides which spans of text denote a
probability and what scalar each one means, so that ``0.637``, ``.637`` and
``63.7%`` all collapse to the single value ``0.637``.

Design rules
------------
1. **Precision over recall.** This layer runs on structured fields and
   market/crowd snapshots. Free prose needs the Stage-2 LLM extractor; this
   module reports ambiguity rather than guessing.
2. **Scale detection is explicit.** The single largest source of silent error is
   confusing a fraction with a percentage. Every span records the
   :class:`Scale` it was read with, so the decision is auditable.
3. **Identical across arms.** The same extracted spans drive both the typed
   treatment inputs and the text-twin baseline inputs (brief section 18), so
   that arms differ only in representation and never in which spans were found.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Iterator, Sequence

__all__ = [
    "Scale",
    "Ambiguity",
    "ProbSpan",
    "canonicalize_value",
    "parse_probability",
    "find_probability_spans",
    "render_probability",
    "rewrite_with_typed",
    "rewrite_with_text",
    "CanonicalizerError",
]

# Clipping bound shared with the encoders/heads. Probabilities are never stored
# as exactly 0 or 1: logit features and log features are undefined there, and
# the upstream reward treats a literal 0.0 as a parse failure (see
# notes/milestone1_baseline_memo.md).
EPS = 1e-6


class CanonicalizerError(ValueError):
    """Raised when a span cannot be canonicalized and the caller asked for strict mode."""


class Scale(Enum):
    """How the surface form's number relates to the probability."""

    FRACTION = "fraction"       # 0.637        -> 0.637
    PERCENT = "percent"         # 63.7%        -> 0.637
    ODDS_RATIO = "odds"         # 1.76:1       -> 0.637
    ONE_IN_N = "one_in_n"       # 1 in 5       -> 0.2
    N_IN_M = "n_in_m"           # three in five -> 0.6


class Ambiguity(Enum):
    """Why a span's scale could not be determined with certainty."""

    NONE = "none"
    #: A bare number in (1, 100] with no ``%`` marker. "63" could be 63% or an
    #: out-of-range fraction. Resolution depends on field context.
    BARE_GT_ONE = "bare_greater_than_one"
    #: A bare ``1`` or ``0``: simultaneously a valid fraction and a degenerate
    #: percentage.
    BARE_BOUNDARY = "bare_boundary"


@dataclass(frozen=True)
class ProbSpan:
    """One detected probability expression.

    Attributes
    ----------
    start, end:
        Character offsets into the source string, so ``text[start:end] == raw``.
    raw:
        The exact matched surface form.
    value:
        The canonical probability in ``[EPS, 1 - EPS]``.
    scale:
        Which :class:`Scale` rule produced ``value`` from ``raw``.
    ambiguity:
        Whether scale detection was certain.
    clipped:
        True if the parsed value fell outside ``[EPS, 1 - EPS]`` and was clipped.
    """

    start: int
    end: int
    raw: str
    value: float
    scale: Scale
    ambiguity: Ambiguity = Ambiguity.NONE
    clipped: bool = False

    @property
    def is_certain(self) -> bool:
        return self.ambiguity is Ambiguity.NONE


# --------------------------------------------------------------------------- #
# Value canonicalization
# --------------------------------------------------------------------------- #


def canonicalize_value(value: float, *, eps: float = EPS) -> tuple[float, bool]:
    """Clip ``value`` into ``[eps, 1 - eps]``.

    Returns ``(clipped_value, was_clipped)``. Non-finite input raises, because
    silently mapping NaN to 0.5 would hide upstream bugs.
    """
    if not math.isfinite(value):
        raise CanonicalizerError(f"non-finite probability: {value!r}")
    if value < eps:
        return eps, value < 0.0 or value != eps
    if value > 1.0 - eps:
        return 1.0 - eps, value > 1.0 or value != 1.0 - eps
    return value, False


# --------------------------------------------------------------------------- #
# Single-value parsing
# --------------------------------------------------------------------------- #

_WORD_NUMBERS: dict[str, float] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "twenty": 20, "fifty": 50, "hundred": 100,
}

#: A signed decimal, allowing a leading dot (".637") and scientific notation.
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"

_PERCENT_UNIT = r"(?:%|\s*(?:percent|per\s?cent|pct\.?))"

_RE_PERCENT = re.compile(rf"(?P<num>{_NUM}){_PERCENT_UNIT}", re.IGNORECASE)
_RE_BARE = re.compile(rf"(?P<num>{_NUM})")
_RE_ODDS = re.compile(rf"(?P<a>{_NUM})\s*(?::|\s+to\s+)\s*(?P<b>{_NUM})", re.IGNORECASE)
_RE_ONE_IN_N = re.compile(
    rf"(?P<a>{_NUM}|[a-z]+)[\s-]+in[\s-]+(?P<b>{_NUM}|[a-z]+)", re.IGNORECASE
)


def _as_number(token: str) -> float | None:
    token = token.strip().lower()
    if token in _WORD_NUMBERS:
        return float(_WORD_NUMBERS[token])
    try:
        return float(token)
    except ValueError:
        return None


def parse_probability(
    text: str,
    *,
    assume_percent_if_gt_one: bool = True,
    strict: bool = False,
) -> ProbSpan | None:
    """Parse a *single* probability out of a short field value.

    This is the function to use on an already-typed field — a prompt's
    ``probability:`` value, a market snapshot column, a tool output. It is not
    a prose scanner; use :func:`find_probability_spans` for that.

    Parameters
    ----------
    assume_percent_if_gt_one:
        When the surface form is a bare number in ``(1, 100]`` with no percent
        marker, interpret it as a percentage. The returned span is flagged
        :attr:`Ambiguity.BARE_GT_ONE` either way, so the decision stays visible.
    strict:
        Raise :class:`CanonicalizerError` instead of returning ``None`` when
        nothing parses, and instead of clipping an out-of-range value.

    Returns
    -------
    The :class:`ProbSpan`, or ``None`` when no probability is found and
    ``strict`` is false.

    Examples
    --------
    >>> parse_probability("63.7%").value
    0.637
    >>> parse_probability(".637").value
    0.637
    >>> parse_probability("1 in 5").value
    0.2
    """
    stripped = text.strip()

    # Order matters: the more specific compound forms are tried before the bare
    # number, otherwise "1 in 5" would parse as the single number 1.
    for matcher in (_match_percent, _match_odds, _match_one_in_n):
        span = matcher(text, stripped)
        if span is not None:
            return _finalize(span, strict=strict)

    m = _RE_BARE.search(text)
    if m is None:
        if strict:
            raise CanonicalizerError(f"no probability found in {text!r}")
        return None

    num = float(m.group("num"))
    ambiguity = Ambiguity.NONE
    scale = Scale.FRACTION
    value = num

    if num in (0.0, 1.0):
        ambiguity = Ambiguity.BARE_BOUNDARY
    elif num > 1.0:
        ambiguity = Ambiguity.BARE_GT_ONE
        if assume_percent_if_gt_one and num <= 100.0:
            scale = Scale.PERCENT
            value = num / 100.0

    return _finalize(
        ProbSpan(m.start(), m.end(), m.group(0), value, scale, ambiguity), strict=strict
    )


def _finalize(span: ProbSpan, *, strict: bool) -> ProbSpan:
    value, clipped = canonicalize_value(span.value)
    if clipped and strict and not (0.0 <= span.value <= 1.0):
        raise CanonicalizerError(
            f"probability {span.value!r} from {span.raw!r} is outside [0, 1]"
        )
    if not clipped:
        return span
    return ProbSpan(
        span.start, span.end, span.raw, value, span.scale, span.ambiguity, clipped=True
    )


def _match_percent(text: str, stripped: str) -> ProbSpan | None:
    m = _RE_PERCENT.search(text)
    if m is None:
        return None
    return ProbSpan(
        m.start(), m.end(), m.group(0), float(m.group("num")) / 100.0, Scale.PERCENT
    )


def _match_odds(text: str, stripped: str) -> ProbSpan | None:
    m = _RE_ODDS.search(text)
    if m is None:
        return None
    a, b = float(m.group("a")), float(m.group("b"))
    if a < 0 or b < 0 or (a + b) == 0:
        return None
    # Odds "a:b in favour" -> p = a / (a + b).
    return ProbSpan(m.start(), m.end(), m.group(0), a / (a + b), Scale.ODDS_RATIO)


def _match_one_in_n(text: str, stripped: str) -> ProbSpan | None:
    m = _RE_ONE_IN_N.search(text)
    if m is None:
        return None
    a, b = _as_number(m.group("a")), _as_number(m.group("b"))
    if a is None or b is None or b == 0:
        return None
    scale = Scale.ONE_IN_N if a == 1 else Scale.N_IN_M
    return ProbSpan(m.start(), m.end(), m.group(0), a / b, scale)


# --------------------------------------------------------------------------- #
# Prose scanning (narrow, high-precision)
# --------------------------------------------------------------------------- #

#: Cue words that type a nearby number as a *forecast* probability rather than
#: an arbitrary proportion. Deliberately short: "turnout was 63.7%" must not
#: match. Widening this set is the Stage-2 LLM extractor's job.
_CUES = (
    "probability",
    "chance",
    "chances",
    "likelihood",
    "odds",
    "confidence",
    "forecast",
    "credence",
    "p",
)

#: Between the cue and the value we allow a short connector phrase, but it may
#: not contain a digit (which would belong to some other quantity) nor a period
#: or newline (which would mean we crossed a sentence boundary).
_RE_CUED = re.compile(
    r"\b(?P<cue>" + "|".join(re.escape(c) for c in _CUES) + r")\b"
    r"(?P<mid>[^.\d\n]{0,40}?)"
    r"(?P<val>"
    rf"{_NUM}{_PERCENT_UNIT}"
    rf"|{_NUM}\s*(?::|\s+to\s+)\s*{_NUM}"
    rf"|{_NUM}"
    r")",
    re.IGNORECASE,
)

#: The reverse order: "63% chance", "three-in-five chance".
_RE_CUED_SUFFIX = re.compile(
    r"(?P<val>"
    rf"{_NUM}{_PERCENT_UNIT}"
    r"|(?:[a-z]+|\d+)[\s-]+in[\s-]+(?:[a-z]+|\d+)"
    r")"
    r"\s+(?:\w+\s+){0,2}?"
    r"\b(?P<cue>" + "|".join(re.escape(c) for c in _CUES) + r")\b",
    re.IGNORECASE,
)


def find_probability_spans(
    text: str,
    *,
    require_cue: bool = True,
    assume_percent_if_gt_one: bool = True,
) -> list[ProbSpan]:
    """Scan ``text`` for probability expressions, returning non-overlapping spans.

    Parameters
    ----------
    require_cue:
        When true (the default and the only setting recommended for prose), a
        number is only reported if a cue word such as "probability", "chance"
        or "odds" types it as a forecast probability. This is what keeps
        "turnout was 63.7%" from being converted.
    assume_percent_if_gt_one:
        Forwarded to :func:`parse_probability` for bare numbers.

    Spans are returned in order of appearance. Where two patterns overlap, the
    earlier start wins and, on a tie, the longer match wins.
    """
    candidates: list[ProbSpan] = []

    for regex in (_RE_CUED_SUFFIX, _RE_CUED) if require_cue else ():
        for m in regex.finditer(text):
            inner = parse_probability(
                m.group("val"), assume_percent_if_gt_one=assume_percent_if_gt_one
            )
            if inner is None:
                continue
            vstart = m.start("val")
            candidates.append(
                ProbSpan(
                    vstart + inner.start,
                    vstart + inner.end,
                    text[vstart + inner.start : vstart + inner.end],
                    inner.value,
                    inner.scale,
                    inner.ambiguity,
                    inner.clipped,
                )
            )

    if not require_cue:
        for m in _RE_PERCENT.finditer(text):
            value, clipped = canonicalize_value(float(m.group("num")) / 100.0)
            candidates.append(
                ProbSpan(
                    m.start(), m.end(), m.group(0), value, Scale.PERCENT, clipped=clipped
                )
            )

    return _dedupe(candidates)


def _dedupe(spans: Iterable[ProbSpan]) -> list[ProbSpan]:
    """Drop overlapping spans, preferring earlier start then longer match."""
    ordered = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    kept: list[ProbSpan] = []
    for span in ordered:
        if kept and span.start < kept[-1].end:
            continue
        kept.append(span)
    return kept


# --------------------------------------------------------------------------- #
# Rendering and matched rewriting
# --------------------------------------------------------------------------- #


def render_probability(value: float, *, decimals: int = 4, as_percent: bool = False) -> str:
    """Render a scalar back to a text surface form.

    Used both to serialize the native head's output for the baseline scorer and
    to build the text twin of a typed example.
    """
    value, _ = canonicalize_value(value)
    if as_percent:
        return f"{value * 100:.{max(decimals - 2, 0)}f}%"
    return f"{value:.{decimals}f}"


def _splice(text: str, spans: Sequence[ProbSpan], replacement) -> str:
    out: list[str] = []
    cursor = 0
    for span in sorted(spans, key=lambda s: s.start):
        out.append(text[cursor : span.start])
        out.append(replacement(span))
        cursor = span.end
    out.append(text[cursor:])
    return "".join(out)


def rewrite_with_typed(
    text: str,
    spans: Sequence[ProbSpan] | None = None,
    *,
    token_format: str = "[PROB={value}]",
    decimals: int = 4,
    **scan_kwargs,
) -> tuple[str, list[ProbSpan]]:
    """Replace detected probability spans with typed tokens (treatment input).

    Returns the rewritten text and the spans used, so the caller can hand the
    *same* spans to :func:`rewrite_with_text` and get a matched baseline.
    """
    if spans is None:
        spans = find_probability_spans(text, **scan_kwargs)
    rendered = _splice(
        text,
        spans,
        lambda s: token_format.format(value=render_probability(s.value, decimals=decimals)),
    )
    return rendered, list(spans)


def rewrite_with_text(
    text: str,
    spans: Sequence[ProbSpan] | None = None,
    *,
    decimals: int = 4,
    as_percent: bool = False,
    **scan_kwargs,
) -> tuple[str, list[ProbSpan]]:
    """Replace detected probability spans with canonical *text* (baseline twin).

    Pass the spans returned by :func:`rewrite_with_typed` so both arms are built
    from an identical span set: the only difference is the representation.
    """
    if spans is None:
        spans = find_probability_spans(text, **scan_kwargs)
    rendered = _splice(
        text,
        spans,
        lambda s: render_probability(s.value, decimals=decimals, as_percent=as_percent),
    )
    return rendered, list(spans)
