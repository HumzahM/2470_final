"""RL reward on the gold corpus: the metric itself.

    reward = -KL(p_after || p)        p clipped to [CLAMP, 1 - CLAMP]

the quantity the gold corpus is scored on, computed the same way: the same
Bernoulli KL (prob_token.scoring.kl_bernoulli), the same 0.001 clamp as
scripts/cv_gold_corpus.py, the same parser as the eval (parse_text). A test
holds the reward and the eval metric equal.

Not the old market reward -- a Brier against a YES/NO DRAWN from p_after.
That existed because the old binary verifier needed a binary outcome; on a
continuous target it adds sampling noise and estimates the same thing.

WHY THE CLAMP MATTERS HERE. With a 0.001 clamp a pinned wrong answer costs
up to ~6.9 nats while a good one earns a few hundredths, so the policy is
pushed away from 0 and 1 by the reward itself -- the "don't move to the
edges" rule the user expects RL to learn rather than be handed.

AN UNPARSED ANSWER is scored as the eval scores it -- the prior, p_before,
as if the model had said nothing -- MINUS a format penalty. Without the
penalty, "never finish" would be exactly as good as "repeat the prior",
and on a hard row that is a better deal than answering; a policy that
learns to run past its token budget would look neutral to the reward.

VeRL detail worth knowing: NaiveRewardManager records a TIMED-OUT score as
0.0, and 0.0 is the BEST possible reward here (-KL <= 0). A string parse
does not time out, but the failure direction is the opposite of harmless.
"""

from __future__ import annotations

import math

from prob_token.scoring import kl_bernoulli, parse_text

#: The eval metric's clamp (scripts/cv_gold_corpus.py CLAMP).
CLAMP = 1e-3
#: Charged on top of the prior's KL when no probability parses.
UNPARSED_PENALTY = 0.1


def clip(p: float) -> float:
    return min(max(float(p), CLAMP), 1.0 - CLAMP)


def gold_kl(p_after: float, p: float) -> float:
    """The eval's KL, with the eval's clamp on the forecast."""
    return float(kl_bernoulli(float(p_after), clip(p)))


def reward_of(p_after: float, p: float, brier: bool = False) -> float:
    """The reward for forecast ``p``: -KL(p_after || p) (belief updating), or
    -(p - y)^2 when the row asks for Brier (binary forecasting, whose prompt
    tells the model it is scored by Brier). Both use the eval's clamp."""
    if brier:
        return -(clip(p) - float(p_after)) ** 2
    return -gold_kl(p_after, p)


def compute_score(data_source=None, solution_str="", ground_truth=None,
                  extra_info=None, **_):
    """VeRL custom_reward_function entry point."""
    info = extra_info or {}
    p_after = float(info.get("p_after", ground_truth))
    p_before = float(info["p_before"])
    # 1.0 on rows scored by Brier (data.binary's rows set extra_info["reward"]);
    # numeric, because VeRL averages every field here into its metrics.
    brier = 1.0 if info.get("reward") == "brier" else 0.0
    value = parse_text(solution_str or "")
    if value is None:
        kl = gold_kl(p_after, p_before)
        return {"score": reward_of(p_after, p_before, brier) - UNPARSED_PENALTY,
                "kl": kl, "parsed": 0.0, "brier": brier,
                "pred": float("nan"), "abs_update": 0.0,
                "p_after": p_after, "p_before": p_before}
    kl = gold_kl(p_after, value)
    return {"score": reward_of(p_after, value, brier), "kl": kl, "parsed": 1.0,
            "brier": brier, "pred": float(value),
            "abs_update": abs(float(value) - p_before),
            # The marker arm's driver patch (prob_token.verl09_marker)
            # rescores from the head and reads the targets back from here.
            "p_after": p_after, "p_before": p_before}
