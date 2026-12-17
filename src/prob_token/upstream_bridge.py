"""Bridge the native probability token into upstream's unmodified pipeline.

The idea
--------
Brief section 5.2 says the native scalar should be converted "to the exact
format required by the evaluation environment" at serialization time. Taken
seriously for the bucket scheme, that collapses the whole intervention to two
string operations at the boundaries of upstream's code:

    prompt  in:  replace the output-format sentence          (arm_prompt)
    output out:  the head's scalar -> "0.6370" in the span (inject_native_probability)

Everything between those two points — upstream's ``extract_answer``,
``extract_probability``, the Llama-4-Scout judge, the Brier computation, the
reward assembly in ``verifier.py``, even their plotting scripts — runs
**completely unmodified**. That is what makes the comparison airtight: the
treatment arm is not scored by our code, it is scored by theirs, with the same
parser that scores the baseline.

It also makes brief Milestone 3 (reward equivalence) true *by construction*
rather than by agreement of two implementations. The guarantee this module
provides, and tests:

    upstream_extract_probability(inject_native_probability(c, p)) == representable(p)

Why this is better than a head for the first experiment
-------------------------------------------------------
No hidden states, no vLLM worker, no extra forward pass, no changes to VeRL's
log-prob bookkeeping, and no new policy-gradient mathematics: the bucket token
is emitted by the ordinary LM head, so it *is* the token policy. The patch to
upstream is a handful of lines at two call sites. See ``notes/decisions.md`` D1,
D9 and D12.

What this module does NOT do
----------------------------
It does not help the continuous-head arms (``prob_marker``). Those need
:mod:`prob_token.readout` or :mod:`prob_token.vllm_worker`, and they are the
follow-up, not the first run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from prob_token.canonicalize import EPS
from prob_token.tokenizer import ProbTokenSpec

__all__ = [
    "representable",
    "inject_native_probability",
    "UPSTREAM_PROBABILITY_RE",
]

#: Upstream's own probability span, copied verbatim from
#: ``verl/utils/reward_score/binary.py`` so this module and their parser agree
#: about where a probability lives.
UPSTREAM_PROBABILITY_RE = re.compile(r"<probability>(.*?)<\/probability>", re.DOTALL)


def representable(value: float, decimals: int = 4) -> float:
    """Round ``value`` to what the serialized text can actually carry.

    The serialization precision defines the representable range, and both the
    native read and the text render must use the *same* definition or they
    disagree at the ends. Concretely: the grid's top bucket is
    ``1 - 1e-6``, which at four decimals renders as ``1.0000`` — and upstream
    reads a literal ``1.0``-valued span fine but a literal ``0.0`` as a parse
    failure, while our own clipping forbids both. So the usable range at
    ``decimals=4`` is ``[0.0001, 0.9999]``, which is 0.01% to 99.99% — finer
    than any forecast needs.

    Making this one function the single definition is what keeps
    :func:`inject_native_probability` and the eval's own readout in exact
    agreement, which is the property the whole bridge rests on.
    """
    step = 10.0**-decimals
    clamped = min(max(float(value), step), 1.0 - step)
    return round(clamped, decimals)


def inject_native_probability(
    completion: str,
    probability: float,
    *,
    decimals: int = 4,
) -> str:
    """Write a scalar into the ``<probability>`` span upstream expects.

    For the **continuous-head** arms, where there is no token to substitute:
    the head produces a scalar out of band, and this places it in the exact
    text form upstream's parser reads, so that arm is also scored by upstream's
    unmodified code.

    If the completion has no ``<probability>`` span, one is appended — upstream
    requires the response to end with it, so appending matches the contract
    rather than inventing a new one.
    """
    rendered = f"{representable(probability, decimals):.{decimals}f}"

    if UPSTREAM_PROBABILITY_RE.search(completion):
        # Replace only the LAST span, since that is the one upstream reads.
        spans = list(UPSTREAM_PROBABILITY_RE.finditer(completion))
        last = spans[-1]
        return completion[: last.start(1)] + rendered + completion[last.end(1) :]
    return f"{completion}\n<probability>{rendered}</probability>"


def blank_native_probability(completion: str) -> str:
    """Make a completion unparseable, for a row where the marker never fired.

    The marker arm reads its probability from the hidden state at the
    ``<|prob|>`` position. When the marker is absent, ``anchor_positions``
    falls back to the sequence's last real token -- a state the head was never
    fitted on -- and the head duly returns something. Job 260281 shows what
    that costs: the marker rate fell from 95% to 55% over twenty steps while
    the fallback rows piled up at a near-constant p of 0.885, which against a
    29% base rate scores about -0.78, and validation Brier went 0.179 -> 0.294.
    None of it appeared as a format failure, because the value was always
    present.

    A missing marker is a FORMAT FAILURE and has to be scored as one, the same
    way the baseline's unparseable text is. This empties the ``<probability>``
    span so upstream's own ``extract_probability`` returns None and upstream's
    own penalty applies -- no new constant, and the two arms are scored by the
    same rule.

    Emptying rather than leaving the text alone is the point. A marker-arm
    rollout that writes a bare decimal instead of the marker must NOT be
    parsed: scoring it would let the treatment arm quietly decay into the
    control, which is the failure mode :mod:`prob_token.readout` was built to
    avoid. So every span is cleared, not just the last one.
    """
    if not UPSTREAM_PROBABILITY_RE.search(completion):
        # Nothing to clear: upstream already cannot parse this, so it is
        # already the format failure it should be.
        return completion
    out = []
    cursor = 0
    for span in UPSTREAM_PROBABILITY_RE.finditer(completion):
        out.append(completion[cursor : span.start(1)])
        cursor = span.end(1)
    out.append(completion[cursor:])
    return "".join(out)
