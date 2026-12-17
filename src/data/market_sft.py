"""SFT and RL data for belief updating on REAL news -> market events.

This replaces the synthetic belief task as the thing the arms are trained and
measured on. The synthetic version existed because the RL available was
binary forecasting, whose prompts carry no probability at all, so an arm
whose distinguishing feature is how it READS a probability had nothing to
read. It solved that with closed-form Bayesian arithmetic, and the price was
that it measured arithmetic rather than belief updating.

The real set now exists and is large enough: 92,428 events at h72 across
3,746 clusters, split by time AND cluster into 44,352 training events
(earlier) and 23,107 held out (later). Every one of its prompts carries a
prior -- the market price before the article -- so the channel has something
to read on the task the project actually cares about.

WHAT THE TARGET IS. ``p_after``: the market price at the end of the window,
quantised to three decimals BEFORE either arm renders it. Both arms are
trained toward the identical number, which is the invariant that keeps the
comparison about the channel rather than about the labels.

WHY SFT ON THIS TEACHES THE CHANNEL AT LEAST AS WELL AS THE SYNTHETIC DID.
In the tied condition the prompt carries "<|prob_in|>0.330" and the digits
are BLANKED, so the only path to the prior is the injected vector. And on
real market data "repeat the prior" is close to the optimal policy -- the
do-nothing baseline scores Brier 0.0668 against 0.0989 for the best model
measured -- so most of the achievable reward IS recovering the injected
number accurately. That makes real-data SFT a purer channel-training signal
than Bayesian arithmetic was, not a weaker one.

WHAT IT NO LONGER TEACHES is arithmetic, deliberately. Job 267103 settled
that this model has no usable edge over a market (shrinkage b = 0.040
against an error 34x its effective edge), so forecasting skill was never the
axis; carrying a belief across an update is.
"""

from __future__ import annotations

import json
import pathlib
import random

from prob_token.market_rewards import DEFAULT_KIND, REWARD_KINDS
from prob_token.probability import OPERATING_DECIMALS

from .market_prompt import build_prompt

__all__ = [
    "DECIMALS",
    "MARKER_IN",
    "MARKER_OUT",
    "NATIVE_PRIOR_CHANNELS",
    "PRIOR_CHANNELS",
    "DATA_SOURCE",
    "load_events",
    "prior_of",
    "target_of",
    "render_prompt",
    "render_completion",
    "matched_example",
    "rl_rows",
]

DECIMALS = OPERATING_DECIMALS
MARKER_OUT = "<|prob|>"
MARKER_IN = "<|prob_in|>"

#: How the PRIOR reaches the model, the experimental axis.
#:
#:   "text"  the prior as decimal digits. The control.
#:   "tied"  the same digits behind the input marker, recovered from the
#:           token ids, injected as the head's own preimage of logit(p), and
#:           the digits blanked so the number arrives once, as a value.
#:
#: There is no "none" here. On the synthetic task it was kept as an
#: identifiability FLOOR, because a prompt with no prior at all bounds what
#: any readout could do. A real market event's prompt without its price is
#: not a floor, it is a different and much harder task, and nothing in the
#: comparison needs it.
PRIOR_CHANNELS = ("text", "tied", "fitted")

#: The channels whose prior arrives as a VECTOR at the input marker, so the
#: prompt renders the marker and the digits beside it and the hook blanks
#: them. "tied" sends it along the readout head's own direction; "fitted"
#: sends it through a projection trained by scripts/fit_prob_input.py. The
#: RENDERING is identical, which is why this set exists rather than a second
#: `== "fitted"` beside every `== "tied"`: a site that tested one and not the
#: other would render a marker arm's prompt with no marker in it, and the
#: assertion below would then be the only thing standing between that and a
#: silently prior-free dataset.
NATIVE_PRIOR_CHANNELS = frozenset({"tied", "fitted"})

#: Contains "binary", which upstream's dispatch and this project's own
#: head-target derivation both key on, so these rows reach the Brier scorer
#: and the ridge refit with no new branch in either.
DATA_SOURCE = "binary/market"

#: Evidence articles and body characters shown. Matched to what the relevance
#: judge READ (2,000 chars) and to build_events' MAX_EVIDENCE (8), so the
#: prompt never claims more evidence than was labelled.
MAX_NEWS = 8
BODY_CHARS = 2000


def load_events(path) -> list[dict]:
    """Events from a split file written by scripts/split_events.py."""
    rows = []
    with pathlib.Path(path).open() as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prior_of(ev: dict) -> float:
    """``p_before`` AS THE MODEL RECEIVES IT: rounded to DECIMALS.

    The prompt renders the prior with ``f"{p0:.3f}"``, and the tied channel
    recovers its value from those rendered digits -- so the number that
    reaches the model is the rounded one, and the raw float differs from it by
    up to half a step. Recording the raw value would be wrong twice:
    ``prob_inputs`` is what scripts/fit_prob_input.py trains the channel
    AGAINST, so the fit would chase a target the hook never injects, and the
    preflight's round-trip check would report a 5.0e-04 mismatch that is
    arithmetic rather than a channel fault (it did).

    It also keeps the two arms honest: text and tied both carry three
    decimals, so the tie transmits the same number through a different
    channel rather than a more precise one.
    """
    return round(float(ev["p_before"]), DECIMALS)


def target_of(ev: dict) -> float:
    """``p_after``, quantised, clamped away from the open interval's ends.

    Quantised in ONE place and before rendering, so neither arm can be
    trained toward a finer target than the other -- the circularity that
    would let the native channel win on label quality instead of on what it
    does at inference.

    Clamped because a price of exactly 0 or 1 is a resolved market, and
    logit() of either is infinite: the tied channel encodes
    z = (logit(p) - b) * w / ||w||^2 and would inject a NaN. p0 is already
    filtered to an unsaturated band when the event is built; p_after is not,
    because filtering on it would be conditioning on the outcome.
    """
    lo = 10.0 ** (-DECIMALS)
    p = round(float(ev["p_after"]), DECIMALS)
    return min(max(p, lo), 1.0 - lo)


def render_prompt(ev: dict, arm: str, *, prior: str = "text",
                  max_news: int = MAX_NEWS,
                  body_chars: int = BODY_CHARS,
                  variant: str = "none") -> str:
    """The event as the arm reads it.

    build_prompt comes from data.market_prompt, which scripts/
    eval_market_update.py imports as well -- so the string trained on and the
    string evaluated on are the same string by construction.
    """
    if prior not in PRIOR_CHANNELS:
        raise ValueError(f"prior must be one of {PRIOR_CHANNELS}, got {prior!r}")
    marker_in = MARKER_IN if prior in NATIVE_PRIOR_CHANNELS else None
    # THE VARIANT TRAVELS WITH THE DATA. The prompt is written into the
    # parquet, so a run trained under one variant and scored under another
    # is measuring the mismatch -- and an RL parquet built before the
    # variant existed cannot be scored under it at all. "none" is the
    # default everywhere and renders byte-identically.
    return build_prompt(ev, max_news, body_chars, arm, marker_in,
                        variant=variant)


def render_completion(ev: dict, arm: str, with_digits: bool = False) -> str:
    """The SFT target text.

    The marker arm emits the MARKER inside the tags and its numeric value is
    supervised through the head, against the same number the text arm writes.
    ``with_digits`` puts both in the target; it is diagnostic scaffolding --
    it lets a frozen-head fit separate "can the readout DECODE an informative
    hidden state" from "can it TEACH one" -- and not a channel.
    """
    t = target_of(ev)
    if arm == "baseline":
        body = f"{t:.{DECIMALS}f}"
    elif arm == "prob_marker":
        body = (f"{MARKER_OUT}{t:.{DECIMALS}f}" if with_digits else MARKER_OUT)
    else:
        raise ValueError(f"arm must be baseline or prob_marker, got {arm!r}")
    return f"<probability>{body}</probability>"


def matched_example(ev: dict, *, prior: str = "text",
                    with_digits: bool = False, **kw) -> dict:
    """Both arms' prompt and completion for one event, plus the target.

    Emitted together so the two arms cannot drift onto different events or
    different labels: the matched-pair constraint is what makes the
    comparison about the channel.
    """
    out = {
        "event_id": ev["event_id"],
        "cluster_id": ev["cluster_id"],
        "window_start": ev["window_start"],
        "target": target_of(ev),
        "p_before": prior_of(ev),
        "prior_channel": prior,
        "baseline_prompt": render_prompt(ev, "baseline", prior=prior, **kw),
        "baseline_completion": render_completion(ev, "baseline"),
        "prob_marker_prompt": render_prompt(ev, "prob_marker", prior=prior,
                                            **kw),
        "prob_marker_completion": render_completion(ev, "prob_marker",
                                                    with_digits=with_digits),
        # WHAT THE HOOKS NEED. ``prob_inputs`` are the values injected at
        # each <|prob_in|>, IN PROMPT ORDER -- the hook injects positionally,
        # so a mismatch between the count of markers and the count of values
        # misaligns silently. ``head_target`` is what the readout is
        # supervised against. scripts/fit_prob_input.py and
        # scripts/fit_head_joint.py both read these.
        "prob_inputs": [prior_of(ev)],
        "head_target": target_of(ev),
    }
    n_markers = out["prob_marker_prompt"].count(MARKER_IN)
    # The TEXT channel carries no input marker by design, so zero is correct
    # there. Checked explicitly rather than by relaxing the assertion,
    # because "no marker" is also what a broken tied rendering looks like.
    want = (len(out["prob_inputs"])
            if prior in NATIVE_PRIOR_CHANNELS else 0)
    if n_markers != want:
        raise AssertionError(
            f"{n_markers} input markers for prior={prior!r} with "
            f"{len(out['prob_inputs'])} values, expected {want}; the hook "
            "injects positionally and would misalign"
        )
    return out


def rl_rows(events, arm: str, *, prior: str = "text", repeats: int = 4,
            seed: int = 0, split: str = "train",
            reward_kind: str | None = None, **kw) -> list[dict]:
    """Verl-schema rows for RL. The outcome is DRAWN, and it has to be.

    Upstream's scorer is

        if resolution == 1:  (1 - p)**2
        else:                p**2

    so a continuous resolution like 0.295 takes the else branch and is scored
    as p**2 -- pushing predictions toward ZERO. Not approximately wrong,
    inverted. Feeding p_after directly would mean editing upstream's reward,
    its head-target derivation and the refit's outcome vector, three places
    that currently agree.

    So y ~ Bernoulli(p_after). Brier against that draw is a proper score for
    p_after -- E[-(p - y)^2] is maximised at p = p_after -- so the gradient
    points at the realised price while every existing path sees the 0/1 shape
    it already handles.

    The cost is variance, paid down by REPEATS rather than ignored: each event
    is emitted ``repeats`` times with independent draws. Expected Brier
    against a drawn outcome is (p - q)^2 + q(1 - q), so even a perfect model
    scores q(1-q); that offset is shared by every arm on the same events, so
    arm-vs-arm differences are unaffected and an absolute number read without
    it looks like a model that cannot forecast.

    The draws are seeded per EVENT, so arm A's copy k of event i and arm B's
    copy k of event i carry the SAME outcome. Otherwise the arms would be
    compared on different labels and the difference would be about the data --
    invisible here, because both label sets are valid.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if reward_kind is not None and reward_kind not in REWARD_KINDS:
        raise ValueError(
            f"unknown reward_kind {reward_kind!r}; known: {REWARD_KINDS}")
    out = []
    for i, ev in enumerate(events):
        prompt = render_prompt(ev, arm, prior=prior, **kw)
        q = target_of(ev)
        rng = random.Random(f"{seed}:{i}")
        for k in range(repeats):
            y = 1 if rng.random() < q else 0
            out.append({
                "data_source": DATA_SOURCE,
                "prompt": [{"role": "user", "content": prompt}],
                "ability": "forecasting",
                "reward_model": {"style": "rule",
                                 "ground_truth": "YES" if y else "NO"},
                "extra_info": {
                    "split": split,
                    "index": len(out),
                    "answer_type": "binary",
                    "answer": "YES" if y else "NO",
                    "resolution": y,
                    # Not read by any scorer. Here so an analysis can recover
                    # what the row was asking, which a 0/1 outcome does not
                    # say -- p_after is the quantity every arm is pushed
                    # toward, and p_before is what "do nothing" would score.
                    # EVERY variant's inputs are carried on EVERY row, so a
                    # reward can be changed without rebuilding the parquet --
                    # the sweep is 4 rewards and rebuilding 44,352 prompts
                    # four times would be four chances to let the arms drift
                    # onto different events.
                    "p_after": q,
                    "p_before": prior_of(ev),
                    "event_id": ev["event_id"],
                    "cluster_id": ev["cluster_id"],
                    "window_start": ev["window_start"],
                    "repeat": k,
                    "example": i,
                    "decimals": DECIMALS,
                    # Pinned ONLY if asked. Normally absent, so the reward is
                    # chosen at submit time through PROB_REWARD_KIND and one
                    # parquet serves all four variants -- rebuilding 44,352
                    # prompts per reward would be four chances for the arms
                    # to drift onto different events.
                    **({"reward_kind": reward_kind} if reward_kind else {}),
                },
            })
    return out


def irreducible(events, repeats: int = 1) -> float:
    """Mean q(1-q): the Brier a PERFECT model scores against drawn outcomes.

    Reported beside any absolute number from this data, because without it a
    correct model looks broken.
    """
    qs = [target_of(e) for e in events for _ in range(repeats)]
    if not qs:
        return 0.0
    return sum(q * (1.0 - q) for q in qs) / len(qs)
