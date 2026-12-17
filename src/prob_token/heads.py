"""Output heads and input embedding for the native probability channel.

Output heads (brief section 5.4) implement the three GRPO-integration
strategies, behind one interface so the training loop does not branch:

=========================  ====================================================
:class:`ScalarSigmoidHead`  Strategy A -- deterministic scalar readout.
:class:`BetaHead`           Strategy B -- stochastic policy over ``p``.
:class:`BucketHead`         Strategy C -- categorical policy over N bins.
:class:`BitHead`            BitTokens-style per-bit readout, for H4.
=========================  ====================================================

Every head exposes ``predict`` (the deterministic value used at evaluation),
``sample`` and ``log_prob`` (used by the policy gradient; degenerate for the
deterministic head), and ``entropy``. That uniformity is what lets the
representation ablation of Table 2 reuse one trainer.

All heads are initialised to output ``p = 0.5`` with near-zero gradient
asymmetry, so a run starts from the uninformative forecast rather than from a
random edge value. Starting at an edge is the main cause of the "edge collapse"
failure mode in brief section 21.
"""

from __future__ import annotations

import abc
import re
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from prob_token.canonicalize import EPS


#: THE SIGMOID HEAD IS NEVER FITTED TO EXACTLY 0 OR 1. A target clipped to
#: [HEAD_TARGET_EPS, 1 - HEAD_TARGET_EPS] before any fitting objective sees it.
#:
#: Why: an MSE fit of ``sigmoid(w.h)`` onto a target of exactly 0 or 1 has no
#: finite optimum for that row -- the loss keeps falling as the logit runs to
#: infinity -- so the head learns to saturate, which reads out as a PINNED
#: answer. On the gold corpus pinned answers are most of the damage: KL with a
#: 0.001 metric clamp lets one 0.0-against-0.54 row outweigh dozens of good
#: ones, and two runs of an identical config differed by 0.10 of hold almost
#: entirely through rows answered exactly 0.0 or 1.0.
#:
#: Applied to FITTING TARGETS ONLY: the offline fit (fit_prob_head,
#: fit_head_joint), the in-RL ridge refit and the in-trainer head loss. The
#: REWARD and every EVAL metric still score against the true outcome -- the
#: head is aimed inside the band, and graded on what actually happened.
#:
#: 0.01 is a decision (2026-11-18), not a fitted value. logit(0.99) = 4.60,
#: well inside ScalarSigmoidHead's +-8 logit clamp, so the clip -- not the
#: clamp -- is now what bounds a fitted head.
HEAD_TARGET_EPS = 0.01


def clip_head_target(y: torch.Tensor, eps: float = HEAD_TARGET_EPS) -> torch.Tensor:
    """``y`` clipped to ``[eps, 1 - eps]``: the only way a target reaches a fit."""
    if not 0.0 < eps < 0.5:
        raise ValueError(f"head target eps must be in (0, 0.5), got {eps}")
    return y.clamp(min=eps, max=1.0 - eps)

__all__ = [
    "ProbHead",
    "ScalarSigmoidHead",
    "BetaHead",
    "BucketHead",
    "EncoderSimilarityHead",
    "BitHead",
    "ProbInputEmbedding",
    "HeadOutput",
    "build_head",
    "HEADS",
]


@dataclass
class HeadOutput:
    """What a head returns for a batch of hidden states.

    Attributes
    ----------
    probability:
        The deterministic prediction in ``(0, 1)``. This is the scalar handed to
        the reward, and it is the only field the baseline comparison depends on.
    log_prob:
        ``log pi(p | h)`` for the sampled value, or ``None`` for a deterministic
        head. Shape matches ``probability``.
    entropy:
        Policy entropy, or ``None`` for a deterministic head. Logged to detect
        the collapse failure modes of brief section 21.
    params:
        Head-specific distribution parameters, for logging.
    """

    probability: torch.Tensor
    log_prob: torch.Tensor | None = None
    entropy: torch.Tensor | None = None
    params: dict[str, torch.Tensor] | None = None


class Standardize(torch.nn.Module):
    """A FIXED per-feature z-score, ``(h - mean) * inv_std``, as buffers.

    For heads read off an intermediate layer (``spec["layer"]``). The
    residual stream there is not normalised -- a few channels carry
    activations orders of magnitude above the rest -- so a LayerNorm (which
    mixes every channel into one row scale) is not the feature map those heads
    were selected on: head_probe_study.py standardises each channel over the
    train rows, and this carries exactly that map. Not trained; the refit
    (pt_refit) holds the prenorm fixed as part of the feature map anyway.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(hidden_size))
        self.register_buffer("inv_std", torch.ones(hidden_size))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return (hidden - self.mean.to(hidden.dtype)) * self.inv_std.to(hidden.dtype)


def head_read_at(spec: dict) -> str:
    """Which position a head reads: "before" (default; the state that
    PREDICTS the marker, t-1) or "marker" (the state AT the marker, t: the
    marker as a learned query attending over the context, 2026-12-14)."""
    r = spec.get("read_at", "before")
    if r not in ("before", "marker"):
        raise ValueError(f"head read_at must be 'before' or 'marker', got {r!r}")
    return r


def head_layer(spec: dict) -> int | None:
    """The decoder depth a head reads (hidden_states numbering: L = output of
    decoder layer L; the model's last L is the final-norm state), or None for
    the final-norm state every head before this read."""
    L = spec.get("layer")
    if L is None:
        return None
    L = int(L)
    if L < 1:
        raise ValueError(f"head layer must be >= 1, got {L}")
    return L


class ProbHead(torch.nn.Module, abc.ABC):
    """Base class mapping a hidden state to a probability.

    Subclasses read the hidden state at the position whose next-token
    prediction was ``[PROB]``. Nothing here assumes a particular model; the head
    only needs ``hidden_size``.

    ``prenorm`` (on by default) puts a ``LayerNorm`` in front of the readout.
    This is not cosmetic. Measured on Qwen3-0.6B, the final hidden state has
    norm ~96 and per-element std ~3.0, while the token embeddings it is compared
    against have norm ~1.1. A bare linear readout on inputs of that scale takes
    enormous logit steps under any reasonable learning rate, saturates the logit
    clamp, and the gradient dies -- which is exactly what happened on the first
    Milestone 2 run (see notes/experimental_log.md). Normalizing first makes the
    head's usable learning-rate range independent of the backbone's activation
    scale, which also means the same head config transfers from the 0.6B
    prototype to the 8B run.

    The norm is initialized to unit gain and zero bias, so the "starts at
    p = 0.5" property is preserved.
    """

    name: str

    def __init__(self, hidden_size: int, *, prenorm: bool | str = True):
        super().__init__()
        self.hidden_size = hidden_size
        if prenorm == "standardize":
            self.prenorm = Standardize(hidden_size)
        elif prenorm is True or prenorm is False:
            self.prenorm = torch.nn.LayerNorm(hidden_size) if prenorm else torch.nn.Identity()
        else:
            raise ValueError(f"prenorm must be True, False or 'standardize', got {prenorm!r}")

    def _normed(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.prenorm(hidden)

    @abc.abstractmethod
    def forward(self, hidden: torch.Tensor, *, sample: bool = False) -> HeadOutput:
        """Map ``hidden`` of shape ``(..., hidden_size)`` to a :class:`HeadOutput`."""

    def predict(self, hidden: torch.Tensor) -> torch.Tensor:
        """Deterministic evaluation-time probability."""
        return self.forward(hidden, sample=False).probability

    #: Whether a refit of THIS head has been MEASURED to work. The solve
    #: below is generic, so this is never "can it run" -- it is "does it
    #: recover a usable probability from the labels one RL run supplies".
    #:
    #: Measured on 8,281 real captured hidden states, label drawn
    #: y ~ Bernoulli(target/1000) so the Bayes floor is known at 0.14975 and
    #: the base rate scores 0.21916, holdout split by prompt:
    #:
    #:   ScalarSigmoidHead     4,097 params  n=256  test 0.168 -> ~0.159
    #:   FactorizedDigitHead 131,102 params  n=512  test 0.15824 (+0.0085)
    #:                                     n=2560  test 0.15702 (+0.0073)
    #:
    #: The digit head was refused outright at first, on a parameter-to-label
    #: heuristic: 131,102 against the binary set's 2,781 questions, 48:1.
    #: That was wrong. Ridge regression is not invalid at p>n, and the digit
    #: head refits slightly BETTER than the sigmoid one and more dispersed
    #: (p_std 0.27 against 0.245). The refusal mattered because the digit
    #: head is the one that WORKS under RL -- 289286 reached 0.17981 while
    #: the sigmoid arm stalled at 0.19974 -- so refusing it meant refit could
    #: only ever be tested on the head that fails.
    refit_supported = False

    def refit_ridge(self, hidden: torch.Tensor, outcome: torch.Tensor, *,
                    groups: torch.Tensor | None = None,
                    lambdas=(1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
                    ranks=(64, 256, 512, 1024, None),
                    holdout: float = 0.2, max_iter: int = 80,
                    generator=None) -> dict:
        """Re-solve ``proj`` from ``(hidden, outcome)`` by ridge regression.

        Generic over the head: the objective is ``(p - y)^2`` on whatever
        ``forward`` returns, so nothing here knows whether the probability
        came from one sigmoid or from three softmaxes composed by place
        value. Only ``proj`` moves.

        HEAD_MODE_REFIT exists because the learning rate was the wrong knob
        to own. At PROB_HEAD_LR=1e-5 the head moved 0.53% in 21 steps; at the
        3e-3 that fitted it offline it rang, head_p_mean alternating
        0.418 0.239 0.592 0.093 0.407 in 289113 -- mean |delta logit| 1.73
        per step, no damping, because Adam steps ~lr per parameter whatever
        the gradient scale and PROB_HEAD_CLIP therefore never restrained it.

        Regularisation is not a refinement here, it is the whole thing. A
        GRPO step supplies 256 INDEPENDENT labels, not 2048: all 8 rollouts
        of a prompt share one outcome. Unregularised at n=256 the sigmoid
        head scored train 0.008 against test 0.264 -- WORSE than the base
        rate -- because the binary set has 2,781 questions against 4,097
        parameters, so n < p permanently and "fit to convergence" means
        interpolate.

        ``prenorm`` is held FIXED and treated as part of the feature map: it
        is what puts the hidden state on a scale a linear readout can use at
        all, and re-solving it jointly would make the problem non-convex for
        no gain.

        THE GRID REACHES 1e-9 because the old floor of 1e-6 was BINDING:
        across 290513 and 290514 the selector chose the floor in 35 of 35
        and 22 of 29 solves, so it was asking for less regularisation than
        the grid offered and both runs reported a boundary rather than an
        optimum. Expected with ~1,600 groups in the buffer -- far more data
        than the n=256 sweep the original grid came from, so the right
        penalty is lower.

        The penalty is SCALE-INVARIANT -- lam multiplies
        ``|proj.weight|^2 * mean||x||^2`` -- because otherwise the number
        means nothing transferable. The first sweep ran on features rescaled
        to ||x|| ~ 1 and chose lam ~ 1e-5, while prenorm is a LayerNorm
        handing the solve ||x|| ~ sqrt(H) = 64; a penalty on w.w scales as
        the SQUARE of the feature scale, so that lam was 4,096x too weak for
        the real head and the default grid built from it was useless.

        ``groups`` is REQUIRED for the selection to mean anything, and
        omitting it was a bug rather than a simplification. Split by row, the
        8 rollouts of one prompt straddle the split: they share an outcome
        and have near-identical hidden states, so the holdout is a near-copy
        of the fit set, scores far too well, and votes for the weakest
        penalty on offer. 289676 did exactly that on its first step -- lam
        pinned to the grid floor with train 0.0808 against holdout 0.1690.

        Returns a metrics dict. A degenerate buffer leaves the head untouched
        and says so in ``status``, because a refit that silently fits a
        constant is the failure this mode exists to avoid.
        """
        if not self.refit_supported:
            raise NotImplementedError(
                f"{type(self).__name__} is not approved for refit mode. The "
                "solve is generic, so this is not a claim that it cannot "
                "run -- it is that no measurement shows it recovers a usable "
                "probability from one RL run's labels. It has "
                f"{sum(q.numel() for q in self.parameters())} parameters "
                "against the binary set's 2,781 questions. Measure it the "
                "way ScalarSigmoidHead and FactorizedDigitHead were "
                "measured and set refit_supported, or use cal_detached."
            )
        proj = getattr(self, "proj", None)
        if proj is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no .proj, so there is no linear "
                "readout for a ridge solve to re-fit"
            )

        dev = proj.weight.device
        # TWO TARGETS, two jobs. `y` is CLIPPED to [0.01, 0.99] and is what the
        # fit and the penalty/rank selection optimise (HEAD_TARGET_EPS). `y_true`
        # is the outcome as it happened, and every number this returns as a
        # BRIER is measured against it -- a Brier against the clipped target
        # would describe the fit, not the forecast, and test_refit_pca caught
        # exactly that when the two were one variable.
        y_true = outcome.to(device=dev, dtype=torch.float32).reshape(-1)
        y = clip_head_target(y_true)
        n = int(y.numel())
        if n < 32 or float(y.min()) == float(y.max()):
            return {"status": "skipped: degenerate buffer",
                    "n": n, "n_positive": float(y.sum())}
        h = hidden.to(device=dev, dtype=torch.float32).reshape(n, -1)
        with torch.no_grad():
            scale = float((self._normed(h) ** 2).sum(dim=1).mean())

        if generator is None:
            generator = torch.Generator(device="cpu").manual_seed(0)

        # Hold out whole GROUPS. With 8 rollouts per prompt the effective
        # sample size is n/8, so a 20% row split leaves far fewer
        # independent questions than it appears to, and a row split leaves
        # none at all.
        n_groups = None
        if groups is not None:
            g = groups.reshape(-1).to(dev)
            if g.numel() != n:
                raise RuntimeError(
                    f"refit got {n} rows and {g.numel()} group ids; the "
                    "holdout split would not correspond to the labels"
                )
            uniq = torch.unique(g)
            k = int(uniq.numel())
            n_groups = k
            if k >= 5:
                order = torch.randperm(k, generator=generator).to(dev)
                held = uniq[order[:int(round(holdout * k))]]
                mask = torch.isin(g, held)
                ho = mask.nonzero(as_tuple=True)[0]
                fit_idx = (~mask).nonzero(as_tuple=True)[0]
            else:
                ho = torch.empty(0, dtype=torch.long, device=dev)
                fit_idx = torch.arange(n, device=dev)
            n_ho = int(ho.numel())
        else:
            perm = torch.randperm(n, generator=generator).to(dev)
            n_ho = max(16, int(round(holdout * n))) if n >= 64 else 0
            ho, fit_idx = perm[:n_ho], perm[n_ho:]

        # WARM START from the head's current weights: L-BFGS converges in far
        # fewer iterations, and consecutive refits stay close, which is what
        # makes this stabler than SGD. Measured on real features over six
        # successive refits on disjoint 256-label draws: mean |delta logit|
        # 0.364, falling 0.633 -> 0.280 as the warm start accumulates,
        # against 1.73 for the 3e-3 SGD head in 289113.
        w0 = [q.detach().clone() for q in proj.parameters()]

        # ── PRINCIPAL-COMPONENT BASIS ────────────────────────────────────
        # The readout has 4,097 SOLVED parameters (proj; prenorm is held
        # fixed as part of the feature map) and the buffer caps at 4,096
        # rows, of which the group holdout takes ~820. So the solve runs at
        # ~3,250 rows against 4,097 parameters -- n < p, and "fit to
        # convergence" is minimum-norm INTERPOLATION rather than regression.
        # 291996 shows the signature: train Brier fell to 0.096 while
        # holdout sat at 0.11-0.13, and lam did NOT tighten in response
        # (1e-7 in 38 solves, 1e-6 in 43), which is what happens when the
        # holdout Brier is nearly flat in lam in that regime.
        #
        # Ridge shrinks softly along every direction. Truncating to the top
        # k principal components instead removes the null-space directions
        # the interpolation is free to roam in, and k is a far more visible
        # knob to the holdout than lam is.
        #
        # THE HEAD IS NOT CHANGED BY THIS. Fitting
        # p = sigmoid(a . P(z - mu) + c) and writing back
        #
        #     w_full = P^T a      b_full = c - (P^T a) . mu
        #
        # is an algebraic identity, so what lands in `proj` is the same
        # 4,097-parameter linear map it always was. Nothing downstream --
        # merge, eval, BLF, the market harness -- sees a different object,
        # and `ranks=(None,)` reproduces the old behaviour exactly.
        #
        # P is ORTHONORMAL, so ||P^T a|| = ||a|| and the scale-invariant
        # penalty carries over to the reduced problem untouched.
        #
        # The basis comes from the FIT ROWS ONLY and stays that way for the
        # final solve. Refitting it on everything would let the holdout
        # inform the basis that selected k -- the same shape of leak as
        # 289676's row-wise split, where the holdout scored far too well and
        # picked the weakest penalty on offer. An unsupervised basis leaks
        # far less than labels do, but "far less" is not a reason to measure
        # a selection against data that helped build it.
        z_all = self._normed(h).detach()
        _all = torch.arange(n, device=dev)
        pca_rows = fit_idx if int(fit_idx.numel()) >= 16 else _all
        want = sorted({int(r) for r in ranks if r is not None})
        max_k = min(max(want) if want else 0,
                    int(pca_rows.numel()) - 1, int(z_all.shape[1]))
        basis = None
        spectrum: dict = {}
        if max_k >= 2:
            zf = z_all[pca_rows]
            mu = zf.mean(dim=0)
            try:
                q = min(int(zf.shape[0]), int(zf.shape[1]), max_k + 16)
                _, sv, v = torch.pca_lowrank(zf - mu, q=q, niter=4)
                basis = (mu, v)                       # v: (d, q), orthonormal
                ev = sv ** 2
                tot = float(ev.sum())
                if tot > 0:
                    # Participation ratio: a scale-free effective rank, so
                    # the log says how many directions the features really
                    # occupy rather than how many were asked for.
                    spectrum["eff_rank"] = float(
                        float(ev.sum()) ** 2 / float((ev ** 2).sum()))
                    csum = torch.cumsum(ev, dim=0) / tot
                    for r in want:
                        if r <= int(csum.numel()):
                            spectrum[f"var_at_{r}"] = float(csum[r - 1])
            except Exception as exc:                  # pragma: no cover
                basis = None
                spectrum["pca_error"] = repr(exc)

        def _write_back(a, c, k):
            """Place the reduced solution into the full-size linear readout."""
            mu, v = basis
            pk = v[:, :k]                             # (d, k), orthonormal
            w_full = (pk @ a.reshape(k, 1)).reshape(1, -1)
            b_full = c - float((w_full.reshape(-1) * mu).sum())
            with torch.no_grad():
                proj.weight.copy_(w_full.to(proj.weight.dtype))
                if proj.bias is not None:
                    proj.bias.fill_(float(b_full))

        def solve(rows, lam, k=None):
            """Fit at penalty ``lam``, in the top-``k`` PC subspace if given.

            Leaves the solution in ``proj`` either way, so ``brier`` and the
            metrics below read the head itself and cannot disagree with what
            was actually fitted.
            """
            if k is not None and basis is not None:
                mu, v = basis
                pk = v[:, :k]
                u = (z_all[rows] - mu) @ pk           # (len(rows), k)
                a = torch.zeros(k, 1, device=dev, dtype=torch.float32,
                                requires_grad=True)
                c = torch.zeros(1, device=dev, dtype=torch.float32,
                                requires_grad=True)
                opt = torch.optim.LBFGS([a, c], max_iter=max_iter,
                                        history_size=20, tolerance_grad=1e-9,
                                        line_search_fn="strong_wolfe")
                tgt = y[rows]

                def closure_k():
                    opt.zero_grad()
                    pr = self._clip(torch.sigmoid((u @ a).reshape(-1) + c))
                    loss = (((pr - tgt) ** 2).mean()
                            + lam * scale * (a ** 2).sum())
                    loss.backward()
                    return loss

                opt.step(closure_k)
                _write_back(a.detach(), float(c.detach()), k)
                return [q.detach().clone() for q in proj.parameters()]

            with torch.no_grad():
                for q, q0 in zip(proj.parameters(), w0):
                    q.copy_(q0)
            opt = torch.optim.LBFGS(list(proj.parameters()),
                                    max_iter=max_iter, history_size=20,
                                    tolerance_grad=1e-9,
                                    line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                p = self(h[rows]).probability
                loss = (((p - y[rows]) ** 2).mean()
                        + lam * scale * (proj.weight ** 2).sum())
                loss.backward()
                return loss

            opt.step(closure)
            return [q.detach().clone() for q in proj.parameters()]

        def brier(rows):
            """REPORTED: against the true outcome."""
            with torch.no_grad():
                return float(
                    ((self(h[rows]).probability - y_true[rows]) ** 2).mean()
                )

        def fit_loss(rows):
            """SELECTED ON: the objective the solve minimised, clipped target.
            Selecting on the true Brier instead would reward the saturated
            solutions the clip exists to discourage."""
            with torch.no_grad():
                return float(
                    ((self(h[rows]).probability - y[rows]) ** 2).mean()
                )

        allrows = torch.arange(n, device=dev)
        # The grid now spans (rank, penalty). `None` -- the full-rank solve --
        # stays in it on purpose: if truncation ever hurts, the holdout picks
        # full rank and this degrades gracefully to the plain ridge it
        # replaced, rather than quietly imposing a worse estimator.
        cand_ranks = [r if r is None else int(r) for r in ranks]
        if basis is None:
            cand_ranks = [None]
        else:
            cand_ranks = [r for r in cand_ranks
                          if r is None or r <= int(basis[1].shape[1])]
            if not cand_ranks:
                cand_ranks = [None]
        best = None
        if n_ho and int(fit_idx.numel()) >= 16:
            for k in cand_ranks:
                for lam in lambdas:
                    solve(fit_idx, lam, k)
                    score = fit_loss(ho)
                    if best is None or score < best[0]:
                        best = (score, lam, k, brier(ho))
            chosen, chosen_k = best[1], best[2]
        else:
            chosen, chosen_k = lambdas[len(lambdas) // 2], None

        # Refit on EVERYTHING at the selected penalty and rank. The holdout
        # exists to pick them, not to be withheld from the final fit. The
        # BASIS is not refit here -- see the note above.
        final = solve(allrows, chosen, chosen_k)
        moved = float(sum(float(((a - b) ** 2).sum())
                          for a, b in zip(final, w0)) ** 0.5)
        with torch.no_grad():
            p = self(h).probability
        return {
            "status": "refit",
            "n": n,
            "n_groups": n_groups,
            "n_holdout": n_ho,
            "feature_scale": scale,
            "n_positive": float(y_true.sum()),
            "lambda": float(chosen),
            "rank": -1 if chosen_k is None else int(chosen_k),
            **{f"pca_{kk}": vv for kk, vv in spectrum.items()},
            # holdout_brier: TRUE outcome, at the selected penalty and rank.
            # holdout_fit_loss: the clipped objective the selection compared.
            "holdout_brier": float(best[3]) if best is not None
            else float("nan"),
            "holdout_fit_loss": float(best[0]) if best is not None
            else float("nan"),
            "train_brier": brier(allrows),
            "weight_delta": moved,
            "p_mean": float(p.mean()),
            "p_std": float(p.std()) if n > 1 else 0.0,
            # IQR as well as std, because the loss-mode arms log both and the
            # dispersion comparison across modes is the one that explained
            # the sigmoid head's deficit: 289285 validated worst (0.1997)
            # exactly when p_std bottomed at 0.0934 and best (0.1782) when it
            # reached 0.1999, while 289286 ran at 0.20-0.30 throughout.
            # Brier = reliability - RESOLUTION + uncertainty, so a compressed
            # p sits near the base-rate floor 0.20618 however calibrated.
            "p_iqr": float(p.quantile(0.75) - p.quantile(0.25)) if n > 1 else 0.0,
        }

    @property
    def is_stochastic(self) -> bool:
        return False

    @staticmethod
    def _clip(p: torch.Tensor) -> torch.Tensor:
        return p.clamp(min=EPS, max=1.0 - EPS)


# --------------------------------------------------------------------------- #
# Strategy A -- deterministic scalar readout
# --------------------------------------------------------------------------- #


class ScalarSigmoidHead(ProbHead):
    """``p = sigmoid(w . h + b)``.

    The simplest intervention and the brief's default preference. ``[PROB]`` is
    the sampled discrete action; the scalar is a deterministic function of the
    hidden state, trained by an auxiliary reward-weighted or calibration loss
    rather than by a policy gradient over ``p``.

    What that buys: no change to the token-level policy, so VeRL's log-prob
    bookkeeping is untouched. What it costs: the scalar is not explored, so the
    only variation in ``p`` across the ``K`` samples for a prompt comes from the
    differing reasoning text that precedes ``[PROB]``. Whether that is enough
    exploration is an empirical question, and the reason :class:`BetaHead` and
    :class:`BucketHead` exist.

    ``w`` is zero-initialised, so the head starts at exactly ``p = 0.5``.
    """

    name = "scalar_sigmoid"
    #: Measured: n=256 labels, selected penalty -> test 0.168 settling
    #: to ~0.159 against a Bayes floor of 0.14975.
    refit_supported = True

    def __init__(self, hidden_size: int, *, logit_clamp: float = 8.0, prenorm: bool | str = True):
        super().__init__(hidden_size, prenorm=prenorm)
        self.proj = torch.nn.Linear(hidden_size, 1)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)
        #: Bounds the logit so a confident run cannot drive ``p`` to a hard 0/1
        #: (brief section 21, "edge collapse"). ``8.0`` admits p in
        #: [3.4e-4, 0.99966], far wider than any forecast needs.
        #:
        #: The bound is applied as a **straight-through** clamp, not a tanh
        #: squash. Measured on a 1024-dim readout: with a tanh squash, one
        #: oversized Adam step saturates the logit and the gradient underflows
        #: to *exactly* 0.0 -- the head is pinned at p = 1 permanently. Under RL
        #: a single bad step is likely, and that failure would look exactly like
        #: the "representation collapse" of brief section 21, i.e. it would be
        #: misread as the intervention failing rather than as our own
        #: parametrisation.
        #:
        #: Straight-through keeps the gradient w.r.t. the pre-clamp logit at 1,
        #: so the gradient stays nonzero (~2.5e-4 when saturated) and the head is
        #: never permanently dead. It is **not** a licence to use a large
        #: learning rate: recovery time scales with how far the pre-clamp logit
        #: ran away, so a blown-up logit can still take very many steps to come
        #: back. The learning rate must be kept sane (<= 1e-2 for a 1024-dim
        #: readout under Adam; see tests/test_head.py) and
        #: ``saturated_fraction`` must be monitored.
        self.logit_clamp = logit_clamp

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        raw = self.proj(self._normed(hidden)).squeeze(-1)
        if self.logit_clamp is None:
            return raw
        bounded = raw.clamp(-self.logit_clamp, self.logit_clamp)
        return raw + (bounded - raw).detach()

    def forward(self, hidden: torch.Tensor, *, sample: bool = False) -> HeadOutput:
        logit = self.logits(hidden)
        p = self._clip(torch.sigmoid(logit))
        saturated = (
            logit.detach().abs() >= self.logit_clamp - 1e-6
            if self.logit_clamp is not None
            else torch.zeros_like(logit, dtype=torch.bool)
        )
        return HeadOutput(
            probability=p,
            params={
                "logit": logit.detach(),
                # Log this: a rising saturated fraction is the early warning for
                # edge collapse (brief section 21).
                "saturated_fraction": saturated.to(p.dtype).mean().detach(),
            },
        )

    # ── the cal_detached interface ────────────────────────────────────────
    #
    # These three exist so this head can be trained under
    # HEAD_MODE_CAL_DETACHED, which is the cell that pairs the readout that
    # won the offline comparison with the only gradient routing that does not
    # destabilise the policy. They are DEGENERATE rather than approximate: a
    # deterministic readout has no spread, so
    #
    #     E[(p - y)^2] = (p - y)^2        exactly, no expectation to take
    #     calibration  = (p - y)^2
    #     variance     = 0
    #
    # which is the whole point of the exact_cal/cal_detached distinction
    # collapsing here. ``exact`` and ``exact_cal`` are the SAME objective for
    # this head, because the variance term they differ over is identically
    # zero -- see the mode-parity test in tests/test_sigmoid_cal_detached.py.

    def expected_brier(self, hidden: torch.Tensor,
                       outcome: torch.Tensor) -> torch.Tensor:
        """``(p - y)^2`` per row. Exact, not an estimate: p is deterministic."""
        p = self(hidden).probability
        return (p - outcome.to(p.dtype)) ** 2

    def expected_brier_parts(self, hidden: torch.Tensor,
                             outcome: torch.Tensor):
        """``(calibration, variance)``, with variance identically zero.

        Returned as a real zero TENSOR rather than a scalar, so a caller that
        logs ``variance.mean()`` or adds it to the loss behaves the same as it
        does for the factorised head instead of raising on a float.
        """
        cal = self.expected_brier(hidden, outcome)
        return cal, torch.zeros_like(cal)



class MLPSigmoidHead(ScalarSigmoidHead):
    """``p = sigmoid(w . GELU(W h + c) + b)``. A NONLINEAR scalar readout.

    Every other head here is linear in the hidden state before its final
    squashing, so none of them tests whether the probability is a nonlinear
    function of ``h``. Parameter COUNT has been tested and is not the lever:
    on frozen states, 4,097 parameters tie 122,910 (digits) and beat 270,402
    (fourier_series). Nonlinearity is a separate axis.

    Offline it does not help either. Same captured states, parameter-free
    LayerNorm features so no candidate gets its own feature map, Adam with
    early stopping on a grouped holdout and weight decay swept, Bayes floor
    0.14975::

        readout      params      n=512     n=2560
        linear         4,097    0.15805    0.15660
        mlp w=32     131,137    0.15780    0.15684
        mlp w=128    524,545    0.15808    0.15850
        mlp w=512  2,098,177    0.15848    0.16054

    At n=512 the best MLP wins by 0.00025, which is noise; at n=2560 linear
    wins and width makes it monotonically worse, which is capacity buying
    overfitting.

    It is implemented anyway, and run at w=32 and w=128, because an offline
    fit on FROZEN states is not the RL setting and this project has already
    been caught by that gap once today: the sigmoid and digit heads tie
    offline (0.15656 against 0.15663) and behaved very differently under RL,
    where the sigmoid arm spent fifty steps climbing out of a compressed
    p_std of 0.0934 while the digit arm sat at 0.20-0.30 from step one. What
    an offline fit cannot measure is how a head TRACKS a backbone that is
    moving under it, and that is the open question here.

    ``proj`` is the OUTPUT layer, so it keeps the name the rest of the file
    expects; ``body`` is the hidden layer. Zero-initialising ``proj`` starts
    the head at exactly ``p = 0.5`` like every other head, and inherits the
    straight-through logit clamp, which is load-bearing: a tanh squash there
    lets one oversized step pin the head at p = 1 permanently.
    """

    name = "mlp_sigmoid"

    #: Not approved. The generic refit solves ``proj`` alone, which from a
    #: frozen body is a well-posed ridge problem but leaves the nonlinearity
    #: untrained -- so a "refit" of this head would silently be a refit of a
    #: random-feature model. cal_detached trains the whole head by gradient,
    #: which is what the RL arms use.
    refit_supported = False

    def __init__(self, hidden_size: int, width: int = 32, *,
                 logit_clamp: float = 8.0, prenorm: bool = True):
        super().__init__(hidden_size, logit_clamp=logit_clamp, prenorm=prenorm)
        if width < 1:
            raise ValueError("width must be at least 1")
        self.width = int(width)
        self.body = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, self.width), torch.nn.GELU(),
        )
        # Replace the inherited Linear(hidden_size, 1) with one reading the
        # body, and zero it so the head still starts at p = 0.5 exactly.
        self.proj = torch.nn.Linear(self.width, 1)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        raw = self.proj(self.body(self._normed(hidden))).squeeze(-1)
        if self.logit_clamp is None:
            return raw
        bounded = raw.clamp(-self.logit_clamp, self.logit_clamp)
        return raw + (bounded - raw).detach()


# --------------------------------------------------------------------------- #
# Fourier head -- Gillman et al., ICLR 2025 (arXiv:2410.22269)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# REMOVED: every head that is not a sigmoid regressor.
#
# FourierHead, BetaHead, BucketHead, BitHead, FactorizedDigitHead and
# EncoderSimilarityHead are gone. Two of them were the methods this project
# decided against and kept carrying anyway:
#
#   BucketHead           1001-way classification over the probability grid
#   FactorizedDigitHead  a classifier per decimal digit
#
# and they were not inert. The arm checkpoints shipped a bucket_1001 head as
# prob_head.pt, so the tied input arm could not start at all: the tie encodes
# the prior as the OUTPUT head's minimum-norm preimage,
# z = (logit(p) - b) * w / ||w||^2, which needs w to be ONE vector. Job 299651
# died on
#
#   size mismatch for proj.weight: copying a param with shape [1001, 4096]
#   from checkpoint, the shape in current model is [1, 4096]
#
# The remaining path is the sigmoid regressor: ScalarSigmoidHead and its
# MLPSigmoidHead subclass, which differ only in the map from hidden state to
# logit. Both emit one scalar through a sigmoid, which is what the tie
# inverts and what head_mode refit re-solves.
# --------------------------------------------------------------------------- #


# REMOVED: ProbInputEmbedding, the brief's section 6.1 input design
# (e(p) = e_PROB + P f(p), with the numeric contribution grown from zero by
# bridge training). It had no caller anywhere in the project. The input side
# that actually runs is the TIE in prob_token/tied_input.py, which encodes
# the prior as the OUTPUT head's minimum-norm preimage rather than through a
# separate learned projection -- so keeping this meant two answers to "how
# does a probability get in", and only one of them was ever measured.


HEADS: dict[str, type[ProbHead]] = {
    ScalarSigmoidHead.name: ScalarSigmoidHead,
    MLPSigmoidHead.name: MLPSigmoidHead,
}


def build_from_spec(spec: dict) -> ProbHead:
    """Rebuild an UNFITTED head from a fit checkpoint's ``spec``.

    ONE dispatch, deliberately. This membership was spelled out twice -- in
    ``fit_prob_head.py``'s CLI dispatch and again in
    ``actor_readout._load_head`` -- and the two copies disagreed.
    ``scalar_sigmoid`` was added to the first and not the second, so a
    sigmoid head could be FITTED successfully and then not loaded for RL at
    all. Callers that LOAD a fitted head go through here.

    ONLY SIGMOID REGRESSORS EXIST NOW. A spec naming a removed variant --
    bucket, bucket_1001, digits_b10_d3, fourier_series, beta, bittoken, or an
    encoder name -- raises rather than falling back, because the fallback is
    what let a 1001-way classifier reach a tied arm that cannot invert one.
    """
    variant = spec["variant"]
    hidden_size = int(spec["hidden_size"])

    # mlp_sigmoid_w<WIDTH>. The width is the head's only hyperparameter and
    # decides its parameter count, so it belongs in the name -- two widths
    # sharing one name would share a CKPT_DIR and overwrite each other.
    m = re.fullmatch(r"mlp_sigmoid_w(\d+)", variant)
    if m:
        return MLPSigmoidHead(hidden_size, width=int(m.group(1)))
    prenorm = spec.get("prenorm", True)
    if variant == "scalar_sigmoid":
        return ScalarSigmoidHead(hidden_size, prenorm=prenorm)
    if prenorm is not True:
        raise ValueError(f"prenorm {prenorm!r} is supported for scalar_sigmoid only")
    raise ValueError(
        f"unknown head variant {variant!r}. The only heads in this project "
        f"are the sigmoid regressors {sorted(HEADS)} and mlp_sigmoid_w<N>; "
        "the classifier heads (bucket_<N>, digits_b<B>_d<D>) and the "
        "fourier/beta/bittoken/encoder heads were removed. A checkpoint "
        "carrying one of those specs predates the removal and has to be "
        "refitted."
    )


def build_head(name: str, hidden_size: int, **kwargs) -> ProbHead:
    """Construct a head by registry name, for config-driven runs."""
    try:
        cls = HEADS[name]
    except KeyError:
        raise KeyError(f"unknown head {name!r}; known: {sorted(HEADS)}") from None
    return cls(hidden_size, **kwargs)

