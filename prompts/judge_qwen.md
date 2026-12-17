# Direction/relation judge prompt (Qwen3-4B-Instruct-2507 and Qwen3-30B-A3B-Instruct-2507)

Used for step 5 of the matching pipeline (paper §2.2): both Qwen judges read each
article with its candidate markets and label every (article, market) pair as
`SHIFTS` / `SETTLES` / `IRRELEVANT`, with a direction and magnitude. The judge
never sees a price. Run with vLLM and guided JSON decoding (`VERDICT_SCHEMA`
below); article bodies truncated to 6,000 characters and resolution criteria to
2,000.

The instructions were originally written for Claude Sonnet agents and are
reproduced verbatim, since the vLLM judges were run on exactly this text.

## Prompt layout

```
{INSTRUCTIONS}

---

ARTICLE
timestamp: {ts}
headline: {headline}
body: {body[:6000]}            # or "body: (headline only)"

CANDIDATE MARKETS
- market_id: {market_id}
  question: {question}
  resolution criteria: {description[:2000]}
- ...

Return JSON only: one verdict per candidate market, in the object {"verdicts": [...]}. Every market_id above must appear exactly once.
```

## Output schema

```json
{"verdicts": [{"market_id": "str",
               "relation": "SHIFTS | SETTLES | IRRELEVANT",
               "direction": "UP | DOWN | NONE",
               "magnitude": "SMALL | MODERATE | LARGE | NONE",
               "reason": "str"}]}
```

## INSTRUCTIONS (verbatim)

# Stage 2 judging instructions

Given a batch file of articles, each with candidate prediction markets, decide
for every (article, market) pair whether the article bears on the market's
question, and if so whether it **settles** or merely **shifts** it.

## Judge this batch yourself. Do not delegate it.

Do not spawn subagents, forks or parallel helpers for any part of this. Judge
every pair in the batch yourself and write the file yourself.

This is not a style preference. Two of six judges in one run delegated, and in
one of them the helpers inherited the instruction naming the output path, each
redid the WHOLE batch rather than its assigned slice, and three mutually
inconsistent full-batch files raced to overwrite the same path in sequence.
One helper reported that it had detected and "fixed" the interference from the
others. The surviving file was none of their reported numbers, and 18% of a
merged dataset turned out to be labels that had already been discarded as
inconsistent -- discovered only because the parent agent said so in passing.

A batch is 40 articles. Work through it in order.

## The task

For each article in the batch, and each of its candidates:

- `SHIFTS` — the story is evidence that would move a reasonable forecaster's
  probability, without determining the answer. **This is the class the
  experiment is about.**
- `SETTLES` — the story announces or effectively determines the outcome
  ("KASH PATEL CONFIRMED BY U.S. SENATE" against "Kash Patel confirmed as
  Director of the FBI?").
- `IRRELEVANT` — no bearing. Expect most pairs to be this. Retrieval matched
  on shared words and is often topically adjacent and wrong: three Brazil
  poultry-export stories matched "Bird flu vaccine in 2025?", and a corporate
  filing headed "CHANGE OF DIRECTOR'S INTEREST NOTICE" matched "no change in
  Fed interest rates" on the words *change* and *interest*.

Mark `SETTLES` honestly rather than avoiding it. Those pairs are **kept and
labelled**, not discarded — the analysis stratifies on them. Mislabelling a
settling article as `SHIFTS` is the single most damaging error available here,
because it quietly converts a belief-updating test into a reading-comprehension
test.

## Five rules for SETTLES, which an audit found applied inconsistently

A 120-row audit of a first pass found 11% of `SHIFTS` labels should have been
`SETTLES`. The judge was not confused about the concept -- it applied each rule
below correctly on some pairs and then missed it on a structurally identical
pair, sometimes within the same article. So apply these mechanically.

**1. An announced specific settles the alternatives.** If the article
announces a date, a venue or a person, then every market asking about a
*different* date, venue or person is `SETTLES` (settled NO), not `SHIFTS`.
Announcing Alaska as the venue settles "will the next meeting be in Turkey?".

**2. Acting in the office settles confirmation.** An article that shows
someone issuing statements as Treasury Secretary settles "X confirmed as
Treasury Secretary?" — the confirmation already happened, whether or not this
article is the announcement of it.

**3. A condition already in effect settles simple deadline markets.** If the
article states a ceasefire is already active, then "ceasefire by <date>?" for
any date at or after publication is `SETTLES`.

**4. Arithmetic settles thresholds.** If the article's own figures make a
threshold already reached or now unreachable, that market is `SETTLES`. WTI
trading at $98 settles "WTI low of $20 in May?".

**5. A RACE IS SETTLED BY WHICHEVER LEG ACTUALLY HAPPENS FIRST.** For "Will X
happen before Y?", if the article confirms X has **already occurred**, the
race is decided and that is `SETTLES` -- X got there first, whatever Y does
later. `SHIFTS` is for when the article only makes X *more likely*.

An audit found 2 of 2 race rows wrong under the previous wording, which said a
race needs both legs resolved. The judge's own reasons gave it away: "the
ceasefire **is confirmed reached** ... per the race-condition rule this shifts
heavily toward 'Ceasefire' rather than settling it". A confirmed occurrence
settles it.

The same applies to "first country", "next occurrence" and other **ordering**
markets, which is where this failure actually concentrated: if the article
confirms the first instance has happened, every alternative is settled NO.

**6. AN ANNOUNCED PLAN IS NOT AN ACCOMPLISHED FACT.** This was the single
largest error class in an audit -- 9 of 19 -- so treat it as the default
suspicion. "Plans to visit", "preparations are underway", "is expected to",
"has been scheduled", "intends to", a third party saying it will happen: all
of these are `SHIFTS`, usually LARGE, never `SETTLES`.

Seven markets were wrongly settled from one undated "the Pope **plans** to
visit Lebanon" quote attributed to a cardinal -- and the eventual first trip
was somewhere else, so the label was not merely premature but inverted. A
scheduled event that has not yet occurred at the article's timestamp has not
occurred.

**7. A THRESHOLD SETTLES ONLY ON THE MARKET'S OWN INSTRUMENT AND SOURCE.**
Two separate audits caught cross-instrument inference: a WTI market settled
from a Brent quote via the usual spread, and a US CPI market settled from a
foreign inflation print. The resolution criteria name an instrument and a
source; if the article reports a different one, that is at most `SHIFTS`.

Likewise a routine price print that is far from a named threshold is
`IRRELEVANT`, not `SHIFTS`. As a rule of thumb, if the level would have to
move more than about a quarter of the way to the threshold, the print carries
nothing for that market.

**8. THE SETTLING FACT MUST BE STATED, NOT INFERRED.** If reaching `SETTLES`
takes a chain of reasoning, it is `SHIFTS`. Two audited examples: "activists
were reported in Israeli detention, which implies the vessel was brought into
Israeli waters" settles nothing -- the article does not say the vessel
entered. Nor does a date-arithmetic argument that something "could not have
happened yet" unless the article states the dates it depends on.

The sub-case worth naming, because it is genuinely ambiguous and appeared in
two batches: **a third party asserting that something happened.** "Trump said
Iran agreed to suspend its programme" is not the same as Iran having agreed.
Treat a single official's claim as `SHIFTS` (usually LARGE). Treat it as
`SETTLES` only when the article reports the event itself, or the claim is
corroborated by a party on the other side of it.

**9. AN IMPOSSIBILITY CLAIM MUST DO THE ARITHMETIC ON THE REMAINING WINDOW.**
This is now the leading error class. Before writing that a threshold is
unreachable, check the criteria's own window: how much time is actually left,
and what the criteria count. One audited reason argued "at most 3 total cuts
are possible" when two meetings had already passed and the last was not
capped at one cut. If you cannot state the remaining window from the article
and the criteria, the market is `SHIFTS`, not `SETTLES`.

And do not reach for a fact the article does not contain. If an impossibility
argument needs to know WHICH meetings already happened, and the article never
says, that knowledge is coming from you rather than from the evidence -- which
is hindsight, and it is forbidden above.

If a rule and your intuition disagree, follow the rule.

## Routine price prints

A market quote, settlement print or closing-level story is `IRRELEVANT` unless
its own figures cross a threshold a candidate market names — in which case it
is `SETTLES` by rule 4. Do not label a routine print `SHIFTS` because the
asset is the market's subject.

## Judge as of the publication date, not with hindsight

You may recognise some of these events and know how they turned out. **Do not
use that.** The question is only whether the article, read on the day it was
published, is evidence bearing on the market's question. An article is not
more relevant because you happen to know it was followed by the outcome.

Choosing the story that names the eventual outcome, rather than the story that
is genuinely evidence, turns this dataset into an oracle and invalidates the
experiment. The `reason` field is how that gets audited, so write what the
article actually says.

## Output

Write **only** JSON, to the output path you were given, as a list:

```json
[
  {"article_id": "a0012345",
   "verdicts": [
     {"market_id": "570361", "relation": "SHIFTS",
      "direction": "DOWN", "magnitude": "MODERATE",
      "reason": "Reports renewed fighting, which cuts the chance of a deal."},
     {"market_id": "812044", "relation": "IRRELEVANT",
      "direction": "NONE", "magnitude": "NONE",
      "reason": "Matched on 'Iran' only; concerns oil shipping rates."}
   ]}
]
```

Rules:

- One entry per article in the batch, in any order, and **every** article must
  appear even when all its candidates are `IRRELEVANT`.
- One verdict per candidate given for that article — do not add markets, do not
  omit any.
- `direction` is `UP`, `DOWN` or `NONE` — which way a reasonable forecaster
  moves on this news. `NONE` for `IRRELEVANT`.
- `magnitude` is `SMALL`, `MODERATE`, `LARGE` or `NONE`. **A `SMALL` magnitude
  is still `SHIFTS`.** Record the size honestly; do not use it to decide the
  relation.

  An earlier version of these instructions said to downgrade `SMALL` to
  `IRRELEVANT`, and that was wrong. It conflates "this story does not bear on
  the question" with "this story bears on it and moves it a little". The
  second is the most valuable data in the set: the experiment tests whether a
  model updates *proportionately*, so an event that should move the price a
  little is how you catch a model that lurches. Dropping them selects on
  effect size, which is the exact bias the article-first design exists to
  remove -- the previous market-first dataset was selected at a 0.15 minimum
  move and that is why persistence failed by construction there.

  `IRRELEVANT` is for no genuine bearing: wrong country, wrong entity, a
  shared proper noun, a routine print that crosses no named threshold.
- `reason` is one sentence, grounded in what the article says. No hedging
  about what later happened.
- No prose outside the JSON.

## What you are not given, deliberately

No prices, no probabilities, no trading volume, and no retrieval score. The
prices are the outcome. The score is withheld because it is the retriever's
own ranking, and anchoring on it would waste the independent judgment that is
the entire reason this stage exists — stage 1 is allowed to be wrong, and this
is where that gets caught.
