"""Reading a probability out of a completion, and scoring a set of them.

Lifted VERBATIM out of scripts/eval_belief_arm.py when the synthetic belief
task was retired. scripts/eval_market_update.py imported these two functions
from that script, so they outlived it and belong here rather than in whatever
evaluation happens to exist.

The head-divergence guard lives here too, for the same reason: every
evaluation that loads a refit head needs it, and HEAD_MODE_REFIT can produce
a runaway rather than a solution at any point in any run.
"""

from __future__ import annotations

import collections
import math
import re
import statistics as st

from .upstream_bridge import UPSTREAM_PROBABILITY_RE

__all__ = [
    "TOLERANCE",
    "NORM_LIMIT",
    "head_norm",
    "is_degenerate",
    "parse_text",
    "summarise",
    "MIN_MARKER_POSITION",
    "MIN_THINK_RATE",
    "reasoning_stats",
    "parse_stated_probability",
]

#: Within this of a round tenth counts as "clustered". 0.0004 because the
#: operating precision is three decimals, so a value that rounds to a tenth
#: at 3dp is one the readout has collapsed onto rather than chosen.
TOLERANCE = 0.0004

#: ||proj.weight|| above which a refit head has diverged. HEAD_MODE_REFIT
#: re-solves the readout by ridge regression every step with no gradient, and
#: when the marker's hidden states are badly conditioned the solution's norm
#: explodes to fit the targets -- with nothing in the training log to say so.
#:
#: The stable runs in this project sit at 1.2-5.2 and the diverged ones at
#: 20-65, so the threshold is a gap and not a fitted parameter. It cost a
#: conclusion once: the arm reported as the best belief-RL result went
#: 20.50 -> 46.65 -> 64.89 across steps and its per-row eval came back with
#: 32.1% unreadable completions and a NEGATIVE correlation with its own
#: prior.
NORM_LIMIT = 10.0


def head_norm(head) -> float | None:
    """``||proj.weight||`` of a loaded head, or None if it has no such
    parameter (an mlp variant, which this check does not cover)."""
    sd = head.state_dict() if hasattr(head, "state_dict") else head
    w = sd.get("proj.weight")
    return None if w is None else w.float().norm().item()


def is_degenerate(norm: float | None, limit: float = NORM_LIMIT) -> bool:
    return norm is not None and norm > limit


#: The marker, stripped before a span is parsed as a number. Not imported
#: from tokenizer.MARKER_SPEC on purpose: this module is used to score
#: completions from checkpoints whose spec may differ, and a literal is the
#: thing those completions actually contain.
_MARKER_RE = re.compile(r"<\|prob(?:_in)?\|>")


def parse_text(text: str) -> float | None:
    """The decimal in the last ``<probability>`` span, or None.

    STRIPS THE MARKER FIRST, which it did not, and that silently emptied a
    whole axis of the measurement. The DIGITS=1 SFT target is

        <probability><|prob|>0.424</probability>

    so the span holds the marker AND the number. ``float("<|prob|>0.045")``
    raises, the except swallowed it, and p_text came back None for 300 of 300
    rows of a real eval -- while every completion plainly contained a
    decimal.

    What that cost: the head's value and the model's own written digits are
    two readouts of the SAME row, and their disagreement is large (0.129
    against 0.045, 0.323 against 0.515 on the first rows of job 301091).
    Comparing them is the most direct test available of whether the
    continuous channel beats digits, since nothing else varies -- same
    prompt, same rollout, same event. It was being thrown away.
    """
    for span in reversed(UPSTREAM_PROBABILITY_RE.findall(text or "")):
        cleaned = _MARKER_RE.sub("", span).strip()
        if not cleaned:
            continue              # a bare marker carries no digits: not text
        try:
            v = float(cleaned)
        except ValueError:
            continue
        if 0.0 <= v <= 1.0:
            return v
    return None


#: Clamp for the log-scale metrics, matching data.market_sft.target_of, which
#: already clamps the target to [1e-3, 1-1e-3]: a price of exactly 0 or 1 is
#: a resolved market and log(0) is not a score.
LOG_EPS = 1e-3


def _clamp(p: float) -> float:
    return min(max(p, LOG_EPS), 1 - LOG_EPS)


def logit(p: float) -> float:
    q = _clamp(p)
    return math.log(q / (1 - q))


def kl_bernoulli(target: float, pred: float) -> float:
    """KL(target || pred) in nats, both read as Bernoulli probabilities.

    WHY THIS AND NOT MAE. Absolute error calls 0.05 -> 0.06 and
    0.95 -> 0.96 the same miss. They are not: the first is a fifth of the
    starting probability and the second a hundredth, and a forecaster who
    cannot tell them apart is not being measured on anything a trader would
    recognise. KL is proper, zero only when the forecast is exact, and it
    grows without bound as a confident forecast approaches the wrong
    boundary -- so it cannot be gamed by shrinking every update toward the
    prior, which is what MAE rewards on this corpus.

    Measured on 1,500 held-out moved events: every prompt variant beat the
    do-nothing rule by at most 0.0008 MAE, and every one of them LOST to it
    under KL, the best by 4%. The MAE edge was the metric flattering small
    absolute errors on low-probability events.
    """
    t, q = _clamp(target), _clamp(pred)
    return t * math.log(t / q) + (1 - t) * math.log((1 - t) / (1 - q))


def summarise(pairs: list[tuple[float, float]], n_rows: int) -> dict:
    """``pairs`` is (predicted, target)."""
    if not pairs:
        return {"n": 0, "format_fail": 1.0}
    pred = [p for p, _ in pairs]
    counts = collections.Counter(pred)
    near = sum(1 for p in pred
               if min(abs(p - k / 10) for k in range(11)) <= TOLERANCE)
    return {
        "n": len(pairs),
        "format_fail": 1 - len(pairs) / max(n_rows, 1),
        "mae": st.mean(abs(p - e) for p, e in pairs),
        "mse": st.mean((p - e) ** 2 for p, e in pairs),
        # THE SCALE-AWARE PAIR. Reported beside mae rather than replacing it,
        # so every number measured before they existed stays comparable.
        "logit_mae": st.mean(abs(logit(p) - logit(e)) for p, e in pairs),
        "kl": st.mean(kl_bernoulli(e, p) for p, e in pairs),
        "distinct": len(counts),
        "distinct_per_100": 100 * len(counts) / len(pred),
        "near_tenth": near / len(pred),
        "two_dp_or_fewer": sum(round(p, 2) == p for p in pred) / len(pred),
        "median_pred": st.median(pred),
        "median_exact": st.median(e for _, e in pairs),
    }


#: Below this response-token index, the marker's hidden state cannot depend on
#: any SAMPLED token, so every rollout in a GRPO group reads the same value,
#: every reward is equal, and the advantage r - mean(r) is identically zero.
#:
#: This is the invariant whose absence voided the ten-arm reward sweep. The
#: SFT target was the whole response -- `<probability><|prob|>0.424</
#: probability>`, 13 tokens -- so <|prob|> sat at index 1, after a single
#: near-deterministic opening tag. The reward moved anyway, because format
#: breakage still varied, and a closing format gate was read as learning.
#: See notes/rl_invalidated_no_reasoning.md.
#:
#: 3 rather than 1: an opening tag may tokenise to more than one piece, so a
#: marker at index 2 is still reachable without sampling anything.
#:
#: AND THE COMPARISON IS ``<=``, WHICH IS THE WHOLE POINT OF THE CONSTANT.
#: The note states the invariant as "not at response position <= 2", and that
#: is one token short of the span it is about. Measured on this project's own
#: tokenizer, ``<probability>`` is THREE pieces:
#:
#:     ['<', 'probability', '>', '<|prob|>', '</', 'probability', '>']
#:
#: so the marker sits at index 3, not 1, and a bound of 2 lets it through.
#: Job 311016 is the second instance: its checkpoint emits
#: ``<probability><|prob|></probability>`` and nothing else -- think_rate 0.0
#: over 1,615 completions, median response 8 tokens -- and the guard reported
#: ``gradient_dead: False`` for a policy with a deterministic opening tag in
#: front of the marker. An RL run (311018) was queued against it and
#: cancelled on this evidence.
#:
#: The suite did not catch the off-by-one because its stub tokenizer splits
#: on whitespace, so ``<probability>`` counts as ONE token and the boundary
#: at 3 was never reached. tests/test_reasoning_stats.py now pins the index
#: with the real tokenizer's count.
MIN_MARKER_POSITION = 3

#: Below this share of completions carrying ``</think>``, the arm is not
#: reasoning at all. Position alone does not say so -- a long preamble with no
#: chain would pass it -- and reasoning is the thing RL needs a policy over.
MIN_THINK_RATE = 0.05

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def reasoning_stats(completions, tok, marker: str = "<|prob|>") -> dict:
    """Does the response reason, and does the marker sit after the reasoning?

    ``marker_pos_min`` is the number that matters. A group of rollouts whose
    marker never moves past :data:`MIN_MARKER_POSITION` has no policy
    gradient, whatever its reward curve does -- so this is reported beside
    the Brier rather than left to a separate diagnostic that nobody runs.

    THE POSITION IS THE LAST MARKER'S, BECAUSE THAT IS THE ONE READ. This
    measured the FIRST marker, and the two are nowhere near each other: the
    stage-2 marker model sprays the token mid-prose, and on the 316396
    canary every one of 100 chains carried several -- a median of 28 and a
    maximum of 285. Their first marker sat at 2.4% of the response and their
    last at 99.8%. ``readout.anchor_positions`` takes
    ``tagged.max(dim=-1)``, the LAST marker, and ``infer_readout.read_
    probabilities`` defaults to ``which="last"`` for the same reason, so the
    first marker's index is not the index anything reads.

    That made ``gradient_dead`` wrong in both directions: a chain whose
    answer marker sits at token 3,000 was flagged at 75 and looked dead,
    while a chain that sprayed a marker early and answered at token 3 would
    have passed. ``marker_pos_first_median`` is kept as what it actually
    was -- a spray diagnostic -- because a chain with many markers is a
    quality problem even though the readout survives it.

    ``tok`` is a tokenizer; positions are token indices WITHIN the response,
    which is the frame the advantage is computed in. Character offsets would
    not answer the question, because the quantity at issue is how many
    decode steps precede the marker.
    """
    if not completions:
        return {"n": 0}
    enc = [tok(c, add_special_tokens=False)["input_ids"] for c in completions]
    lens = sorted(len(e) for e in enc)
    think = sum(1 for c in completions if _THINK_CLOSE in c)

    think_toks = []
    for c in completions:
        if _THINK_CLOSE not in c:
            continue
        body = c.split(_THINK_CLOSE)[0].split(_THINK_OPEN)[-1]
        think_toks.append(len(tok(body, add_special_tokens=False)["input_ids"]))

    # The marker's token index, found by re-encoding the prefix before it
    # rather than by scanning ids for the marker's own id: a tokenizer that
    # does not treat the marker as one piece would make an id scan silently
    # return nothing, and "no marker" and "marker at 0" are opposite verdicts.
    pos, first_pos, n_markers = [], [], []
    for c in completions:
        if marker not in c:
            continue
        n_markers.append(c.count(marker))
        # rsplit: the LAST marker, which is the one the readout anchors on.
        pos.append(len(tok(c.rsplit(marker, 1)[0],
                           add_special_tokens=False)["input_ids"]))
        first_pos.append(len(tok(c.split(marker)[0],
                                 add_special_tokens=False)["input_ids"]))

    out = {
        "n": len(completions),
        "think_rate": think / len(completions),
        "median_response_tokens": lens[len(lens) // 2],
        "median_think_tokens": (
            sorted(think_toks)[len(think_toks) // 2] if think_toks else 0),
        "marker_rate": len(pos) / len(completions),
    }
    if pos:
        s = sorted(pos)
        out["marker_pos_min"] = s[0]
        out["marker_pos_median"] = s[len(s) // 2]
        out["gradient_dead"] = s[len(s) // 2] <= MIN_MARKER_POSITION
        # The spray, which the readout survives and the SFT target does not:
        # training on a chain with 28 markers teaches 28 markers.
        f = sorted(first_pos)
        out["marker_pos_first_median"] = f[len(f) // 2]
        m = sorted(n_markers)
        out["markers_per_response_median"] = m[len(m) // 2]
        out["markers_per_response_max"] = m[-1]
    # NOT REASONING AT ALL, which position alone does not catch: an arm could
    # pad a preamble past MIN_MARKER_POSITION and still never think. The
    # market SFT's target is the 35-character answer span with no chain in
    # any of its 2,000 rows, so a checkpoint fine-tuned on it answers
    # immediately -- and RL from there optimises a three-token prefix.
    out["no_reasoning"] = out["think_rate"] < MIN_THINK_RATE
    return out


#: A percentage the model wrote in prose, e.g. "around 60% probability".
_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
#: A bare decimal in [0, 1], e.g. "0.42" or ".6".
_FRAC_RE = re.compile(r"(?<![\d.])(0?\.\d+)(?![\d])")


def parse_stated_probability(text: str) -> float | None:
    """The probability the model STATED IN PROSE, or None if it is unclear.

    WHY THIS EXISTS. The marker arm writes ``<|prob|>`` where the baseline
    writes digits, so :func:`parse_text` has nothing to read -- it dropped 97
    of 100 chains on the first canary. But the arm still argues its way to a
    number in the chain of thought, and that number is the arm's own belief,
    which is what a self-consistent SFT target needs.

    Markers are stripped FIRST, because the stage-2 marker model sprays them
    mid-prose on these off-distribution prompts -- measured
    ``60.3<|prob|><|prob|>`` inside a sentence and
    ``<probability><|prob|><|prob|>.6<|prob|><|prob|></probability>`` as the
    span. Without stripping, every regex below reads a truncated number.

    PERCENTAGES ARE PREFERRED over bare decimals, and that ordering is the
    whole difficulty. The same model wrote "the previous day's 40.315" for a
    prior rendered as 0.403 and concluded "around 60% probability", so it
    moves between scales inside one chain. An explicit ``%`` is the only
    unambiguous statement of scale it makes, so it wins; a bare decimal in
    [0, 1] is next; anything else is refused rather than guessed, because a
    wrong scale is a 100x error in the SFT label and there are more events
    than we need.

    The LAST match wins: the chain revises, and its conclusion is at the end.
    """
    if not text:
        return None
    clean = _MARKER_RE.sub("", text)
    # Prefer the tail: a chain states its conclusion last. Searching the
    # whole string and taking the final match does that without having to
    # guess where the conclusion starts.
    pct = _PCT_RE.findall(clean)
    if pct:
        v = float(pct[-1]) / 100.0
        if 0.0 < v < 1.0:
            return v
    frac = _FRAC_RE.findall(clean)
    if frac:
        v = float(frac[-1])
        if 0.0 < v < 1.0:
            return v
    return None
