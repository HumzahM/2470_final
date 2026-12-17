"""The market-update prompt, in one place.

Lifted VERBATIM out of scripts/eval_market_update.py so that training and
evaluation cannot drift apart. The arm comparison is measured through this
prompt; two copies would have to be kept in agreement by hand, and the failure
would look like an arm effect.

scripts/eval_market_update.py imports from here now, so the eval's prompt is
this prompt by construction rather than by inspection, and a test asserts the
rendered output is byte-identical to what it produced before the move.
"""

from __future__ import annotations

TEMPLATE = """You are tracking a prediction market.

Question: {question}
Resolution criteria: {criteria}

The market price on {t0} was {p0_rendered}.

News published between {t0} and {t1}:
{news}

{ask}
{instruction}"""

#: The format sentence. Both arms read the same one (see MARKER_INSTRUCTION).
BASELINE_INSTRUCTION = (
    "Your final answer should be the probability and your response SHOULD "
    "STRICTLY END with <probability> </probability> tags."
)
#: 2026-12-16: the marker arm now reads the SAME sentence as the text arm.
#: The old one ("Emit the single token <|prob|> there; its numeric value is
#: read directly from the model.") asked for a token the policy may no longer
#: sample (PT_BAN_MARKER=1): the forced path is the only way <|prob|> enters a
#: sequence -- after </think> at the first <probability> (PT_STOP_AFTER_THINK=1)
#: -- so the model is asked for <probability>score</probability> and we take
#: over at the tag. Under the old sentence phi-4-reasoning ran into the 8192
#: cap on ~50% of rollouts (text arm: 9%) and was read mid-thought (364265).
#: Every run before 2026-12-16 used the old sentence.
MARKER_INSTRUCTION = BASELINE_INSTRUCTION


#: ── WHAT THE MODEL IS ASKED FOR ─────────────────────────────────────────
#:
#: A SEPARATE AXIS FROM THE CLAUSES, because it changes the QUANTITY rather
#: than the advice. Every CLAUSE below is counsel about how far to move a
#: price; these two sentences change what is being estimated at all, so they
#: cannot share the clause mechanism without making a 2x2 look like one
#: 20-way sweep.
#:
#: "price" is the original and MUST render byte-identically: every number in
#: notes/ was measured through it, and a test asserts the string.
#:
#: "event" asks for the model's own posterior on the question instead of its
#: guess at what traders did. The target is unchanged -- still the market
#: price at t+h -- so this is a claim that a model's belief about the world
#: tracks the market's revision better than its model of the market does.
#: THE TWO QUANTITIES ARE NOT THE SAME THING and the gap is not noise: the
#: price at t+h still carries whatever the market has not resolved, while a
#: terminal belief does not, so a model that is genuinely better calibrated
#: than the market would score WORSE here while being more right. Read a win
#: as "this framing agrees with the market's revision more", never as "this
#: framing forecasts better".
ASKS = {
    "price": "Given this news, estimate what the market price was on {t1}.",
    "event": ("Given this news, estimate the probability that this question "
              "resolves Yes, as of {t1}."),
}
ASK_KINDS = tuple(ASKS)


#: An ANCHORING clause, opt-in, tested against the measured defect.
#:
#: The baseline's updates are directionally informative and far too large:
#: rho(update, realised move) = +0.098 with 53.2% sign agreement, inside an
#: update whose sd is 0.1995 against the move's 0.1394, and the
#: cross-fitted optimum is to shrink the update to a QUARTER of itself
#: (notes/market_benchmark_audit.md). The prompt it was trained and scored
#: under says only "estimate what the market price was", which invites a
#: confident revision and says nothing about how far prices usually travel.
#:
#: NO CORPUS STATISTICS HERE, deliberately. Quoting the measured move
#: distribution would be tuning the prompt on the dataset, and worse, the
#: right number differs between the whole corpus and the moved-market cut --
#: so a prompt carrying the unfiltered base rate would systematically
#: under-move on the filtered set and the two conditions would stop being
#: comparable. This clause is the prior knowledge any careful forecaster
#: has, which a production system may also use.
ANCHOR_CLAUSE = (
    "Prediction market prices usually move only a little on a single piece "
    "of news, and most news is already partly expected. Start from the price "
    "you were given and move away from it only as far as this news actually "
    "justifies: a decisive, surprising development warrants a large change, "
    "while routine or already-anticipated news warrants a small one or none "
    "at all."
)

#: SYMMETRIC: the anchor clause plus explicit permission to move far. The
#: anchor over-corrected -- mean absolute update 0.0275 against a mean
#: realised move of 0.1620 -- so this tests whether the damping can be kept
#: while the timidity is removed, which is the difference between a scale
#: fix and a calibration fix.
SYMMETRIC_CLAUSE = (
    "Prediction market prices usually move only a little on a single piece "
    "of news, because most news is already partly expected. But when a "
    "development genuinely changes the odds, the price moves a long way, and "
    "a forecast that always stays near the old price is as wrong as one that "
    "always jumps. Judge how much this particular news changes the odds, and "
    "move that far -- no further, and no less."
)

#: PRICED IN: reason about surprise rather than about size. The corpus's own
#: already-priced confound is real (build_events records pre_move_24h for
#: it), so this asks the model for the judgement the audit says the task
#: actually turns on. If it helps, it should help the DIRECTION, which is the
#: only channel on this task that would be new information rather than
#: rescaling.
PRICED_IN_CLAUSE = (
    "Before deciding, ask what the market already expected. News that merely "
    "confirms what traders anticipated moves the price very little, however "
    "dramatic it reads; only genuine surprises move it far. Weigh how much of "
    "this news was already priced into the figure you were given."
)

#: STEPWISE: a reasoning scaffold, direction before magnitude. The measured
#: defect is that direction is weak (sign agreement 0.572) and magnitude is
#: wild, and the two are decided in one step. Separating them tests whether
#: the direction is weak because it is never committed to on its own.
STEPWISE_CLAUSE = (
    "Work in three steps. First decide which way this news pushes the "
    "probability: up, down, or not at all. Second decide how big a change it "
    "justifies, remembering that most single news items justify a small one. "
    "Only then state the resulting price."
)

#: MARKET NOT TRUTH: the question asks where the PRICE went, not what is
#: true. A model answering the latter overshoots systematically whenever it
#: believes it knows better than the market, which is the shape of the
#: measured error -- an informative direction applied far too strongly.
MARKET_CLAUSE = (
    "You are forecasting where this market's price ended up, not what you "
    "believe the right probability is. Traders had already weighed the "
    "evidence when they set the price you were given, so your answer should "
    "be your best guess at their revised consensus rather than your own "
    "independent estimate."
)

#: TINY: harder damping, aimed straight at beating the do-nothing rule.
#: Under the anchor clause the cross-fitted optimum is STILL to shrink the
#: update to 0.40 of itself, which says the best policy on this task moves
#: less than the anchor does -- small, well-directed nudges. Rescaling the
#: anchor policy optimally scores 0.1598 against hold's 0.1620, so a prompt
#: that produces that scale natively should beat hold with no post-hoc fit.
#: No corpus number here either: "a few points" is domain prior knowledge, a
#: forecaster's instinct rather than a measurement of this dataset.
TINY_CLAUSE = (
    "Most of the time the right answer is within a few points of the price "
    "you were given. A single news item rarely justifies more, and a "
    "forecast that swings far on ordinary news is wrong more often than it "
    "is right. Adjust the price by a small amount in the direction this news "
    "points, and reserve a large change for news that plainly settles part "
    "of the question."
)

# ---- round two: the two mechanisms that worked, combined ----
#
# Measured on the 1,500 rows all seven round-one variants scored, against
# MAE(hold) = 0.1588:
#
#   anchor     mean |update| 0.0170, raw MAE 0.1580  -- the only one BELOW
#              hold, and it got there by scale alone (sign 0.548)
#   priced_in  sign agreement 0.593, the best direction of any variant, and
#              raw MAE 0.1699 because its update is twice too large
#   tiny       moved MORE than anchor (0.0293) and its direction fell to
#              chance (0.512): "within a few points" reads as permission to
#              move a few points ALWAYS, where anchor's "only as far as
#              justified" makes the move contingent on the news. The lever
#              is contingency, not a smaller number.
#
# So these three pair the direction mechanism with the scale mechanism, kept
# near each other in length so the comparison is not about text volume.

#: Surprise decides the direction, contingency decides the size.
SURPRISE_ANCHOR_CLAUSE = (
    "Ask what the market already expected. News that merely confirms what "
    "traders anticipated moves the price very little, however dramatic it "
    "reads; only a genuine surprise moves it far. Move away from the price "
    "you were given only as far as the surprise in this news justifies."
)

#: The same, from the consensus framing that also damped well.
CONSENSUS_SURPRISE_CLAUSE = (
    "You are forecasting the traders' revised consensus, not your own view "
    "of the truth. They had already priced what they expected when they set "
    "the figure you were given, so ask how much of this news is genuinely "
    "new to them, and move only as far as that would move them."
)

#: Surprise plus the two-sided permission, which had the best update-move
#: correlation in round one.
SURPRISE_SYMMETRIC_CLAUSE = (
    "Most news is already partly expected and barely moves a price; a "
    "genuine surprise moves it a long way. Judge how much of this news the "
    "market had not already priced, and move that far -- no further, and no "
    "less, since a forecast that always stays put is as wrong as one that "
    "always jumps."
)

#: ── Clauses aimed at the model's own RELIABILITY, not at the news ────────
#:
#: The nine clauses above all ask the same question -- how much does this news
#: justify? -- and differ only in how they frame it (surprise, priced-in,
#: stepwise, consensus). None of them addresses the thing the h6 KL
#: decomposition says is actually costing the money.
#:
#: That decomposition, on 1,865 h6 rows under `anchor`: the model moves the
#: price on about two thirds of rows and gets the DIRECTION right on 58.6% of
#: those. The rows it gets right improve on the do-nothing rule by 27%. The
#: rows it gets wrong cost 170%, because KL is convex and punishes a
#: confident miss far harder than it rewards a confident hit. The wrong rows
#: outweigh the right ones nearly four to one, and that difference IS the
#: whole deficit to the do-nothing rule.
#:
#: So the quantity to change is not how far the news justifies moving -- the
#: model already under-moves relative to the realised move, by a factor of
#: almost four -- but how much CONFIDENCE it places in its own reading of the
#: direction. Sweeping a scaling of the model's own update shows the target
#: is small: shrinking it by a fifth ties the do-nothing rule exactly, and by
#: a little over half reaches the best a single constant can do.
#:
#: NO CLAUSE MAY QUOTE ANY OF THOSE NUMBERS, and the test suite enforces it
#: for digits. The reason generalises past digits: an error rate written out
#: in words is still a corpus statistic, and still differs between the full
#: corpus and the moved cut. These clauses therefore say "often wrong", never
#: how often.

#: UNRELIABLE: name the failure mode. The model is not told to move less; it
#: is told that its own direction call is unreliable, and left to work out
#: that a hedged price follows. The distinction matters -- "move less" is
#: what `anchor` and `tiny` already say, and they do not close the gap.
UNRELIABLE_CLAUSE = (
    "Your reading of which way this news pushes the price will often be "
    "wrong, because a single wire item is thin evidence about a market you "
    "cannot see trading. Report the price you would defend knowing that, "
    "rather than the price that would be right if your reading of the "
    "direction is correct."
)

#: HALFWAY: the same correction stated as an instruction rather than a fact
#: about the model. A verbal shrinkage coefficient. Pairs against UNRELIABLE
#: to separate "told the model it is unreliable" from "told the model what to
#: do about it" -- if only this one works, the model cannot act on the first.
HALFWAY_CLAUSE = (
    "Decide where this news points, then report a price part of the way "
    "from the price you were given toward that destination rather than all "
    "of the way to it. Go the full distance only when the news is "
    "unambiguous, decisive, and clearly about this exact market."
)

#: EXPECTED: ask for an expectation explicitly. The model is being scored by
#: a proper scoring rule, which is minimised by the conditional MEAN, and
#: nothing in any prompt so far says so -- "estimate the price" invites a
#: point guess at the modal outcome instead.
EXPECTED_CLAUSE = (
    "Report an average over what might happen, not your single most likely "
    "story. Weigh the chance that this news was already priced, or does not "
    "bear on this market, or points the other way, and give the price that "
    "balances those possibilities against the one you find most plausible."
)

#: ABSTAIN: the cheapest correction available, aimed at a measured fact --
#: the model already leaves the price untouched on about a third of rows,
#: and those rows score EXACTLY the do-nothing rule. Moving more of the
#: ambiguous rows into that bucket improves the mean without needing any
#: better reading of the news.
ABSTAIN_CLAUSE = (
    "If you cannot say which way this news pushes this particular market, "
    "or whether it bears on it at all, repeat the price you were given "
    "unchanged. An unchanged price is the right answer far more often than "
    "it feels like it should be, and is always better than a guessed "
    "direction."
)

#: ANCHOR_UNRELIABLE: the best clause measured so far, plus the one axis none
#: of the nine covers. Here because a sweep of single axes cannot tell
#: whether they compose, and the two are about different things -- how far
#: the news justifies moving, and how much to trust one's own reading of it.
ANCHOR_UNRELIABLE_CLAUSE = (
    "Prediction market prices usually move only a little on a single piece "
    "of news, and most news is already partly expected. Your reading of "
    "which way it pushes the price will also often be wrong. Move away from "
    "the price you were given only as far as the news justifies, and hedge "
    "that move for the chance you have misread it."
)

#: ASK FOR THE MECHANISM, not for a smaller number.
#:
#: Every clause above is a statement about SIZE -- move less, move only as
#: far as justified, the market already priced it. This one says nothing
#: about size: it asks the model to work out what the news does to the event
#: before naming a figure. So it is the one clause that can be read together
#: with either ask without arguing with it, which is what makes the 2x2
#: interpretable.
#:
#: IT IS NOT A CHAIN-OF-THOUGHT SWITCH. These are reasoning models and they
#: already reason unprompted -- a median 1,668 response tokens on Qwen3-8B
#: and 6,817 on Qwen3.8-27B. What this changes is what the chain is ABOUT.
REASON_LIKELIHOOD_CLAUSE = (
    "Before answering, reason explicitly about how this news bears on the "
    "event: what it makes more or less likely, what it rules out, and what "
    "it leaves open. Then give the number that reasoning implies."
)

#: Each variant is ONE clause placed before the format sentence. Keyed here
#: so a sweep is data rather than four more branches, and so
#: PROMPT_VARIANTS cannot drift from what instruction_for can render.
CLAUSES = {
    "anchor": ANCHOR_CLAUSE,
    "tiny": TINY_CLAUSE,
    "symmetric": SYMMETRIC_CLAUSE,
    "priced_in": PRICED_IN_CLAUSE,
    "stepwise": STEPWISE_CLAUSE,
    "market": MARKET_CLAUSE,
    "surprise_anchor": SURPRISE_ANCHOR_CLAUSE,
    "consensus_surprise": CONSENSUS_SURPRISE_CLAUSE,
    "surprise_symmetric": SURPRISE_SYMMETRIC_CLAUSE,
    "unreliable": UNRELIABLE_CLAUSE,
    "halfway": HALFWAY_CLAUSE,
    "expected": EXPECTED_CLAUSE,
    "abstain": ABSTAIN_CLAUSE,
    "anchor_unreliable": ANCHOR_UNRELIABLE_CLAUSE,
    "reason_likelihood": REASON_LIKELIHOOD_CLAUSE,
}

#: The prompt variants. "none" is the condition every existing number was
#: measured under and MUST render byte-identically; a test asserts it.
PROMPT_VARIANTS = ("none",) + tuple(CLAUSES)


def instruction_for(arm: str, variant: str = "none",
                    oracle_direction: str | None = None) -> str:
    """The format sentence, with the anchoring clause BEFORE it if asked.

    Before, because the clause is about the forecast and the format sentence
    is about the output span -- and the format sentence has to stay last, so
    "SHOULD STRICTLY END with <probability> </probability>" is the final
    instruction the model reads. Putting the clause after it measurably
    weakens format compliance on an 8B model, which would confound a
    calibration result with a parsing one.
    """
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; "
                         f"known: {PROMPT_VARIANTS}")
    base = BASELINE_INSTRUCTION if arm == "baseline" else MARKER_INSTRUCTION
    head = base if variant == "none" else f"{CLAUSES[variant]} {base}"
    if oracle_direction is None:
        return head
    # FIRST, before the clause and the format sentence. The clause is advice
    # about how far to move and the oracle sentence changes what the model is
    # being asked, so it has to be read before the advice it reframes; the
    # format sentence still ends the instruction.
    return f"{oracle_sentence(oracle_direction)} {head}"


#: ── THE ORACLE-DIRECTION DIAGNOSTIC: READS THE OUTCOME ──────────────────
#:
#: This sentence tells the model which way the price actually went. It is
#: derived from `p_after`, which is the TARGET, so a prompt carrying it has
#: the answer's sign in it. NOTHING MEASURED WITH IT IS A BENCHMARK NUMBER
#: and every figure from such a run carries the appendix star, permanently.
#:
#: It exists to answer one question that cannot be asked any other way: given
#: the direction for free, can the model size the move? The sign and the size
#: are entangled in a point forecast -- a wrong sign costs 78% of hold while a
#: right one buys 31%, so magnitude skill is invisible underneath direction
#: error. Fixing the sign by fiat is the only way to isolate the other half.
#:
#: Simulating it by taking the model's |update| and substituting the true sign
#: answers a WEAKER question, because it cannot capture the model's behavioural
#: response to being told. The model currently leaves 43% of rows unmoved,
#: which is consistent with hedging an uncertain direction; told the
#: direction, it may commit instead. That difference is the whole reason to
#: spend a GPU hour on the real thing.
ORACLE_DIRECTION_SENTENCE = (
    "The market price did in fact move {direction} over this window; your "
    "task is only to estimate how far."
)
ORACLE_DIRECTIONS = ("up", "down")


def oracle_sentence(direction: str) -> str:
    if direction not in ORACLE_DIRECTIONS:
        raise ValueError(f"direction must be one of {ORACLE_DIRECTIONS}, "
                         f"got {direction!r}. A flat move has no direction to "
                         f"give, so such rows belong OUT of the diagnostic "
                         f"rather than in it under a third label.")
    return ORACLE_DIRECTION_SENTENCE.format(direction=direction)


#: Characters of the market's resolution criteria shown to the model. Was
#: 600 against a median description of 762, so most were cut mid-clause --
#: and the criteria are what distinguish a US CPI market from a foreign
#: print, which is exactly the distinction the judge needed them for.
CRITERIA_CHARS = 2000


def render_prior(p0: float, input_marker: str | None) -> str:
    """The prior as the arm reads it: decimal text, or a value on a marker.

    ``input_marker`` is not None for the tied-input arm, where the prompt
    carries "<|prob_in|>0.330" and the embedding hook recovers 0.330 from the
    token ids, replaces the marker's embedding with the head's own preimage of
    logit(0.330), and blanks the digits so the number reaches the model once,
    as a value. Both arms therefore spend the same characters on the number --
    the marker is the only addition -- so prompt length is matched rather than
    confounded.
    """
    text = f"{p0:.3f}"
    return text if input_marker is None else f"{input_marker}{text}"


def window_stamp(ts: str, horizon_hours=None) -> str:
    """The window edge as the model reads it: a date, or a date and time.

    DATES ONLY AT A DAY OR MORE, which is what every number this project has
    reported was measured under. At a sub-day horizon the two edges fall on
    the same date, so a date-only prompt asks "the price on 2026-03-20 was
    0.33, estimate what it was on 2026-03-20" -- a question with no horizon
    in it at all, which the model can only answer by guessing which of the
    two it means. The horizon is the whole experiment at h6, so it has to be
    visible.
    """
    if horizon_hours is None or float(horizon_hours) >= 24:
        return ts[:10]
    return ts[:16].replace("T", " ") + " UTC"


def build_prompt(ev: dict, max_news: int, body_chars: int,
                 arm: str = "baseline",
                 input_marker: str | None = None,
                 variant: str = "none",
                 oracle_direction: str | None = None,
                 ask: str = "price") -> str:
    # A forecasting question carries its own prompt (data.binary): the arms
    # differ only in its format sentence, and none of the market fields apply.
    if ev.get("question_prompt"):
        from data.binary import arm_prompt
        return arm_prompt(ev["question_prompt"], arm)
    lines = []
    # PARENTHESISED. `a or b[:n]` applies the cap only to the fallback, so
    # `selected` -- which is the path every built event uses -- was never
    # capped at all and max_news silently did nothing on the main path.
    for c in (ev.get("selected") or ev.get("candidates", []))[:max_news]:
        body = (c.get("body") or "")[:body_chars].strip()
        lines.append(f"- [{c['ts'][:10]}] {c['headline']}"
                     + (f"\n  {body}" if body else ""))
    if ask not in ASKS:
        raise ValueError(f"unknown ask {ask!r}; known: {ASK_KINDS}")
    t1 = window_stamp(ev["window_end"], ev.get("horizon_hours"))
    return TEMPLATE.format(
        question=ev["question"],
        criteria=(ev.get("description") or "n/a")[:CRITERIA_CHARS],
        t0=window_stamp(ev["window_start"], ev.get("horizon_hours")),
        t1=t1,
        p0_rendered=render_prior(ev["p_before"], input_marker),
        news="\n".join(lines) or "- (no relevant news found)",
        ask=ASKS[ask].format(t1=t1),
        instruction=instruction_for(arm, variant, oracle_direction))
