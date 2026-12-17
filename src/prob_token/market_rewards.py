"""The reward variants for news -> market belief updating.

WHY MORE THAN ONE. Upstream's reward is Brier against a BINARY resolution,
and on this task that choice is doing more work than it looks. Measured over
the 44,352 training events (h72, earlier half of the cluster-and-time split):

    copy the prior (p_hat = p0)                     MSE 0.01763
    oracle DIRECTION, constant magnitude E|m|       MSE 0.01273   +0.00491
    oracle MAGNITUDE, direction at the measured 57% MSE 0.03055   -0.01292
    oracle direction AND magnitude                  MSE 0.00000   +0.01763

Three things follow, and each one is a reward.

1. 72% of the headroom is MAGNITUDE, not direction: perfect direction with a
   constant move size captures only 0.00491 of 0.01763.

2. Magnitude skill is WORTHLESS below 75% direction accuracy. A correctly
   sized move in the wrong direction costs 4x the same move in the right one,
   so oracle magnitude beats doing nothing only when 4(1-a) < 1. Measured
   direction accuracy is 56.9% overall and 50.3% on moves above 0.20 -- the
   biggest moves are directionally RANDOM. Scoring the signed error therefore
   spends the gradient on a quantity the news does not carry.

   READ 2 NARROWLY -- it is about ORACLE magnitude at UNCONDITIONAL accuracy,
   and measurement since has gone the other way on both counts. Conditioned
   on the model's OWN update size, direction reaches 0.639 at h6 (top
   tercile, 607 rows) against 0.488 for the best prior-only rule, rising to
   0.703 on large moves; and the magnitude that pays is not the oracle's but
   a SHRUNK version of the model's, which scores 0.941 of hold under KL where
   the raw policy scores 1.353. So the gradient is worth spending on
   magnitude after all -- as a scale correction, not as a size prediction.
   notes/market_benchmark_audit.md has the tables; `kl` below is the reward
   that follows from them.

3. The Bernoulli draw costs 0.11588 of pure variance -- 6.6x the entire
   signal -- and exists only because upstream's scorer branches on
   `resolution == 1` and reads a continuous 0.295 as "not 1", scoring it as
   p**2 and pushing predictions toward ZERO. Scoring against the realised
   price directly removes it.

WHAT DOES NOT WORK, so it is not here. An excess-return reward over any
baseline -- do-nothing, toward-extreme, toward-middle -- is a no-op. Within a
GRPO group every rollout shares the row, so p0 and the outcome are constant
and the group-mean advantage cancels any p_hat-independent term exactly.
Verified numerically: the rewards differ by a constant 0.4489 and the
advantages are identical to 1e-12. The baseline belongs in the REPORTED
metric, never in the reward.

Nor are `(p_hat-p0)(p1-p0)` or `sign(p_hat-p0)(p1-p0)`. Both are monotone in
p_hat, so the optimum is unbounded and the policy decalibrates to the
extremes. Every rule here is a proper scoring rule for the quantity it names.
"""

from __future__ import annotations

import math
import os

from .scoring import kl_bernoulli

__all__ = [
    "REWARD_KINDS",
    "ENV_VAR",
    "reward_kind_from_env",
    "DEFAULT_KIND",
    "DIRECTION_KAPPA",
    "MAGNITUDE_SIGMA",
    "GATE_EPS",
    "CAPPED_MAE_LAMBDA",
    "FORMAT_PENALTY",
    "KL_CAP",
    "WORST_BRIER",
    "market_reward",
]

#: Every variant, with the quantity each one is a proper score FOR.
#:
#:   bernoulli  p_after, via y ~ Bernoulli(p_after). Upstream's rule, kept as
#:              the control: it is what every earlier number was measured on.
#:   continuous p_after, scored against the realised price. Same target,
#:              none of the draw's variance.
#:   magnitude  E[|move|]. Direction-free BY CONSTRUCTION, which is the point:
#:              a wrong sign costs nothing, so the 75% threshold disappears
#:              and no capacity goes to a 57%-predictable quantity.
#:   direction  P(up), through u = sigmoid(kappa * (p_hat - p0)). Magnitude-free
#:              by saturation: past ~0.3 of move, overshooting is free.
#:   gated_mag  the direction GATES the magnitude credit. Wrong direction, or
#:              no move at all, scores exactly 0; the right direction scores
#:              a bonus that rises to 1 as the predicted move SIZE approaches
#:              the realised one. This is the shape the task actually has --
#:              direction is the easy part and gates whether the magnitude
#:              estimate is worth anything -- and it has three properties the
#:              others do not:
#:
#:              - COPYING THE PRIOR SCORES THE FLOOR. p_hat = p0 has no
#:                direction, so it gates to 0 while any correct move scores
#:                above it. Under upstream's rule copying is near-optimal.
#:              - FLAT EVENTS GIVE NO SIGNAL rather than noise. 28.2% of
#:                events move less than 0.01 and their direction is a coin
#:                flip; below GATE_EPS every rollout scores 0, so the group
#:                advantage is identically zero and the event teaches
#:                nothing. The reward self-selects onto events that have a
#:                direction, with no filtering of the dataset and so no
#:                selection on the outcome.
#:              - IT IS NOT A PROPER SCORING RULE, and that is the trade.
#:                The optimum is the conditional mean move size among
#:                correctly-signed events, a selected subpopulation, so p_hat
#:                is not a calibrated forecast. It answers "how big a move
#:                does this news imply, given the direction" and nothing
#:                more.
REWARD_KINDS = ("bernoulli", "continuous", "magnitude", "direction",
                "gated_mag", "capped_mae", "kl")

#: Upstream's rule. The default everywhere, so an unset field reproduces every
#: number measured before this module existed.
DEFAULT_KIND = "bernoulli"

#: Slope of the direction map. 7.5 puts one RMS move (0.1328) at u = 0.73, so
#: a typical move reads as meaningful-but-not-certain confidence. It is a free
#: parameter and wants the same convexity check the input scale got: too small
#: and every event reads as 0.5, too large and the sign alone saturates it.
DIRECTION_KAPPA = 7.5

#: Magnitude tolerance for ``gated_mag``, as a GAUSSIAN rather than a tent.
#: A tent is zero beyond its width, which would make a right-direction wild
#: overshoot indistinguishable from a wrong direction AND give it no gradient
#: to improve on; the Gaussian is always positive and always has a slope.
#: 0.05 grades the actual distribution: perfect scores 1.0, off by 0.05
#: scores 0.37, off by 0.10 scores 0.018, against a median move of 0.027 and
#: an RMS of 0.133.
MAGNITUDE_SIGMA = 0.05

#: Below this realised move there is no direction to get right. 28.2% of
#: events move less than 0.01, and the judge's direction label agrees with
#: the sign only 54.0% of the time in that band -- a coin flip. Such events
#: score 0 for every rollout, so they contribute no advantage at all.
GATE_EPS = 0.01

#: Largest loss ``kl`` will charge for a READABLE answer.
#:
#: WHY A CAP IS NOT OPTIONAL. KL is unbounded, and under the 1e-3 clamp that
#: scoring.kl_bernoulli uses it reaches 6.89 for a confident miss. The
#: unreadable-answer floor is -WORST_BRIER + FORMAT_PENALTY = -1.25. So an
#: UNCAPPED KL reward would pay a policy to emit garbage rather than a
#: confidently wrong number -- the one failure mode that cannot be read off a
#: reward curve, because the run would look like it was learning format
#: discipline while actually learning to refuse the hard events.
#:
#: 1.0 is not a tuned value: it is what every other kind here bottoms out at
#: (bernoulli, continuous, magnitude and direction all have worst readable
#: loss exactly 1.0), which keeps the same WORST_BRIER-sized margin to the
#: floor that they have. test_every_reward_kind_beats_the_format_floor pins
#: the invariant for any kind added later.
#:
#: WHAT THE CAP COSTS. Beyond it a rollout gets the worst readable reward and
#: no slope, so a wild miss cannot be graded against a wilder one. That is
#: acceptable where a proper scoring rule's gradient is not: within a GRPO
#: group such a rollout already earns the most negative advantage available,
#: and at the measured operating point the cap is far away -- mean KL at h6 is
#: 0.056 and the cap binds only past roughly q=0.9 against p=0.2.
KL_CAP = 1.0

#: The toll ``capped_mae`` charges for moving the WRONG WAY, per unit moved.
#:
#: The rule is absolute error whose penalty is capped at what holding the
#: prior would have cost, plus this toll:
#:
#:     loss = min(|p - q|, |p0 - q| + CAPPED_MAE_LAMBDA * |p - p0|)
#:
#: lambda = 1 is plain absolute error; lambda = 0 makes a wrong direction
#: cost exactly what standing pat costs, i.e. free.
#:
#: WHY NOT PLAIN ABSOLUTE ERROR (lambda = 1). p0 predicts q well, so the
#: lowest-error policy is to ECHO THE PRIOR: measured on the 1,524 held-out
#: events both arms scored, MAE(hold) is 0.0730 against the baseline arm's
#: own 0.1099. An MAE reward's dominant solution is therefore to stop
#: updating, and it would report that as a 34% improvement.
#:
#: WHY NOT ZERO EITHER, which is the rule as first proposed. With a wrong
#: direction free, the reward cannot tell a tracker from a guesser. Measured
#: at lambda = 0 over those same events: the marker arm -- whose input
#: channel injects a constant, which restates its own prior correctly in 4
#: chains out of 1,554, MAE 0.2855 -- scores 0.0552 against the baseline's
#: 0.0557. The broken arm WINS. It moves 0.278 on average, so a right guess
#: closes ground and a wrong one is costless. Zero is also flat in the
#: magnitude of a wrong move, so every wrong-direction rollout in a GRPO
#: group earns an identical reward, the advantage is zero, and the event
#: contributes no gradient -- the sibling of the trap that killed the
#: excess-return rewards above.
#:
#: WHY 0.25. Three orderings have to hold at once and they hold together
#: only on lambda in [0.1, 0.25]:
#:
#:     baseline < marker       the reward can tell them apart  (fails at 0)
#:     baseline < echo prior   timidity is not optimal      (fails at >=0.3)
#:     honest magnitude < full send  aggression is not optimal (fails at 0)
#:
#: At every lambda >= 0.1 the best policy on the board is oracle direction at
#: the honest median magnitude, which is the policy we want the optimum to
#: BE; at lambda = 0 it was oracle direction at full send instead.
#:
#: The upper edge is a fact about today's policy -- echo beats the baseline at
#: lambda >= 0.3 only because the baseline is currently worse than holding --
#: so it relaxes as the arm improves and 0.25 was chosen against the weakest
#: version of it. scripts/reward_reference_policies.py recomputes the table.
CAPPED_MAE_LAMBDA = 0.25

#: Unreadable completions. Upstream charges -1.25 (a 0.25 Brier plus a -1
#: format term) and that is kept IDENTICAL across variants: the arms differ in
#: what a readable answer earns, never in what silence costs, or a variant
#: could win by making the marker easier to emit rather than the forecast
#: better.
FORMAT_PENALTY = -1.0
WORST_BRIER = 0.25


#: The run-level selector. The reward is chosen at SUBMIT time rather than
#: baked into the parquet, so one built dataset serves all four variants --
#: which is what keeps the arms on identical events. A row may still pin a
#: kind, and an explicit row wins; that is for a mixed dataset, not the sweep.
ENV_VAR = "PROB_REWARD_KIND"


def reward_kind_from_env() -> str | None:
    """The variant this run selected, or None for upstream's own rule."""
    return os.environ.get(ENV_VAR, "").strip() or None


def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def market_reward(
    probability: float | None,
    *,
    kind: str = DEFAULT_KIND,
    resolution: int | None = None,
    p_after: float | None = None,
    p_before: float | None = None,
    kappa: float = DIRECTION_KAPPA,
    lam: float = CAPPED_MAE_LAMBDA,
) -> float:
    """The reward for one rollout. Unreadable answers score FORMAT_PENALTY.

    ``resolution`` is the Bernoulli draw and is used only by ``bernoulli``.
    ``lam`` is the wrong-direction toll and is used only by ``capped_mae``.
    The others read ``p_after`` and ``p_before``, which is why
    data.market_sft puts both in every row's ``extra_info`` regardless of
    which variant a run selects -- so a reward can be changed without
    rebuilding the parquet.
    """
    if kind not in REWARD_KINDS:
        raise ValueError(
            f"unknown reward kind {kind!r}; known: {REWARD_KINDS}"
        )
    # Identical across variants, and checked BEFORE anything else: the
    # comparison is about what a readable answer earns.
    if probability is None or not (-0.1 <= probability <= 1.1):
        return -WORST_BRIER + FORMAT_PENALTY

    p = _clip01(float(probability))

    if kind == "bernoulli":
        if resolution is None:
            raise ValueError("bernoulli needs resolution")
        y = int(resolution)
        return -((1.0 - p) ** 2 if y == 1 else p ** 2)

    if p_after is None:
        raise ValueError(f"{kind} needs p_after")
    q = _clip01(float(p_after))

    if kind == "continuous":
        return -((p - q) ** 2)

    if kind == "kl":
        # THE EVAL METRIC, AS A REWARD. Every other kind here optimises
        # something the harness then reports a DIFFERENT number for; this one
        # is the quantity the result is judged on, so a gain cannot be an
        # artefact of the objective disagreeing with the readout.
        #
        # It is a proper scoring rule for E[p_after | news], which is what a
        # calibrated forecast of a continuous price means, and it is the rule
        # that revealed the overshoot the whole market leg turned out to be:
        # a shrunk update scores 0.941 of hold under it while the raw model
        # scores 1.353.
        #
        # Its optimum ABSENT news signal is to echo the prior, because
        # p_after given p_before is a near-martingale. That is a feature: the
        # floor is well defined and a policy that learns nothing converges to
        # it rather than to a decalibrated extreme.
        return -min(kl_bernoulli(q, p), KL_CAP)

    if p_before is None:
        raise ValueError(f"{kind} needs p_before")
    p0 = _clip01(float(p_before))

    if kind == "capped_mae":
        # Absolute error, with the penalty capped at the cost of holding the
        # prior plus a toll on the distance moved. A wrong-direction move
        # always lands further from q than p0 does, so the cap binds exactly
        # on wrong directions and on overshoot past q -- which is why a full
        # send gains nothing on an event that is still open.
        hold = abs(q - p0)
        return -min(abs(p - q), hold + lam * abs(p - p0))

    if kind == "magnitude":
        return -((abs(p - p0) - abs(q - p0)) ** 2)

    if kind == "gated_mag":
        m = abs(q - p0)
        if m < GATE_EPS:
            return 0.0                      # no direction to get right
        moved = p - p0
        if moved == 0.0 or (moved > 0) != (q > p0):
            return 0.0                      # not moved, or moved the wrong way
        return math.exp(-(((abs(moved) - m) / MAGNITUDE_SIGMA) ** 2))

    # direction: a proper Brier on the SIGN, through a saturating map.
    d = 1.0 if q > p0 else 0.0
    u = 1.0 / (1.0 + math.exp(-kappa * (p - p0)))
    return -((u - d) ** 2)
