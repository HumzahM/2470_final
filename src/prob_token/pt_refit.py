"""Refit the marker head on the policy's OWN states, after every update.

The frozen-head RL arm read the SFT head off a backbone that GRPO kept
moving, so the reward (and the eval) scored a readout fit to states the
model no longer produces. Here the head is re-solved every step from the
hidden states the CURRENT weights produce at <|prob|>.

FIT. Soft-label logistic regression, i.e. minimise the mean of
CE(y, sigmoid(logit)) -- which is KL(y || p) plus a constant, so the head is
fit on the metric itself (the SFT head was fit by Brier, which under-weighs
confident misses that the KL punishes hardest). The linear map keeps the SFT
head's feature map (its prenorm) and is shrunk TOWARD the SFT head, not
toward zero:

    logit_i = o_i + z_i . d          o_i = the SFT head's logit
    min  mean CE(y_i, sigmoid(logit_i)) + lam * s * |d|^2

with z the prenormed state plus a constant column (so the bias moves under
the same penalty) and s = mean |z|^2, which makes lam scale-free (as
heads.refit_ridge). With few rows the head stays the SFT head; as on-policy
rows accumulate it moves. Solved in the n-dimensional dual (d = Z^T alpha,
representer theorem) by IRLS -- n is ~1-2k rows against 4k features.

NO LEAKAGE INTO THE REWARD. The rows scored at step t never fit the head
that scores them: the current step's prompts are split into K folds by
prompt and each fold is read by a head fit on the buffer (earlier steps)
plus the OTHER folds. lam is chosen by grouped CV on the buffer alone.

BUFFER. The last ``max_rows`` rows, whole steps, oldest dropped first. At
128 rows/step the default is 10 steps -- under the 13 steps an epoch takes
on the gold folds, so a prompt's own earlier rows have aged out before it
comes back.
"""

from __future__ import annotations

import math

LAMBDAS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # 1e-4 floor was binding (342249)
TARGET_EPS = 0.01        # heads.HEAD_TARGET_EPS: the fit's target clip
LOGIT_CLAMP = 8.0        # ScalarSigmoidHead.logit_clamp


def _sig(x):
    import torch
    return torch.sigmoid(x)


def kl_mean(y, logit):
    """Mean KL(y || sigmoid(logit)) with the metric's clamps."""
    import torch
    from prob_token.pt_rl_signals import CLAMP
    p = _sig(logit.clamp(-LOGIT_CLAMP, LOGIT_CLAMP)).clamp(CLAMP, 1 - CLAMP)
    t = y.clamp(CLAMP, 1 - CLAMP)
    return float((t * torch.log(t / p) + (1 - t) * torch.log((1 - t) / (1 - p))).mean())


def solve_dual(K, o, y, lam_s, iters=12, alpha0=None):
    """IRLS for min mean CE(y, sig(o + K a)) + lam_s * a^T K a. Returns a."""
    import torch
    n = K.shape[0]
    a = torch.zeros(n, dtype=K.dtype) if alpha0 is None else alpha0.clone()
    eye = torch.eye(n, dtype=K.dtype)

    def obj(a_):
        f = o + K @ a_
        ce = torch.nn.functional.softplus(f) - y * f       # CE up to a constant
        return float(ce.mean() + lam_s * (a_ @ (K @ a_)))

    cur = obj(a)
    for _ in range(iters):
        f = o + K @ a
        s = _sig(f)
        g = (s - y) / n
        w = (s * (1 - s)).clamp_min(1e-6) / n
        a_new = torch.linalg.solve(w[:, None] * K + 2 * lam_s * eye, w * (K @ a) - g)
        step = 1.0
        while True:                                         # damped Newton
            cand = a + step * (a_new - a)
            v = obj(cand)
            if v <= cur + 1e-12 or step < 1e-3:
                break
            step *= 0.5
        if abs(cur - v) < 1e-10:
            a, cur = cand, v
            break
        a, cur = cand, v
    return a


class OnPolicyRefit:
    """Holds the SFT prior, the row buffer, and the current refit head."""

    def __init__(self, head, *, max_rows: int = 1280, folds: int = 4,
                 lambdas=LAMBDAS, iters: int = 12):
        import copy

        import torch
        proj = head.proj
        # a COPY: Module.to is in place, and the caller's head must keep its dtype
        self.prenorm = copy.deepcopy(head.prenorm).to("cpu", torch.float64).eval()
        self.w0 = proj.weight.detach().to("cpu", torch.float64).reshape(-1)
        self.b0 = float(proj.bias.detach().reshape(-1)[0]) if proj.bias is not None else 0.0
        self.max_rows, self.folds, self.iters = int(max_rows), int(folds), int(iters)
        self.lambdas = tuple(float(x) for x in lambdas)
        self.lam = max(self.lambdas)          # no data yet: stay at the prior
        self.buf: list[tuple] = []            # (Z, o, y, g) per step
        self.w, self.b = self.w0.clone(), self.b0
        self.steps = 0

    # features ------------------------------------------------------------
    def featurize(self, hidden):
        """(Z with constant column, prior logit o)."""
        import torch
        with torch.no_grad():
            z = self.prenorm(hidden.to("cpu", torch.float64))
        o = z @ self.w0 + self.b0
        c = math.sqrt(float((z ** 2).sum(1).mean())) if z.shape[0] else 1.0
        if not hasattr(self, "_c"):
            self._c = c                       # fixed at the first batch
        ones = torch.full((z.shape[0], 1), self._c, dtype=z.dtype)
        return torch.cat([z, ones], 1), o

    def _scale(self, Z):
        return float((Z ** 2).sum(1).mean())

    def _stack(self, parts):
        import torch
        if not parts:
            return None
        return tuple(torch.cat([p[k] for p in parts]) for k in range(4))

    def _fit(self, Z, o, y, lam):
        K = Z @ Z.T
        a = solve_dual(K, o, y, lam * self._scale(Z), iters=self.iters)
        return Z.T @ a                         # d = Z^T a, (D+1,)

    # lam -------------------------------------------------------------------
    def _choose_lam(self):
        import torch
        st = self._stack(self.buf)
        if st is None:
            return self.lam
        Z, o, y, g = st
        groups = torch.unique(g)
        if groups.numel() < 6:
            return self.lam
        gen = torch.Generator().manual_seed(1000 + self.steps)
        perm = groups[torch.randperm(groups.numel(), generator=gen)]
        k = 3
        fold_of = {int(u): i % k for i, u in enumerate(perm.tolist())}
        f = torch.tensor([fold_of[int(x)] for x in g.tolist()])
        best = None
        for lam in self.lambdas:
            tot = 0.0
            for j in range(k):
                tr, te = f != j, f == j
                d = self._fit(Z[tr], o[tr], y[tr], lam)
                tot += kl_mean(y[te], o[te] + Z[te] @ d) * int(te.sum())
            tot /= len(y)
            if best is None or tot < best[0]:
                best = (tot, lam)
        return best[1]

    def predict_logit(self, hidden):
        """The CURRENT head's clamped logit (before this step is absorbed)."""
        import torch
        with torch.no_grad():
            z = self.prenorm(hidden.to("cpu", torch.float64))
        return (z @ self.w + self.b).clamp(-LOGIT_CLAMP, LOGIT_CLAMP)

    def predict(self, hidden):
        """p under the CURRENT head (before this step is absorbed)."""
        import torch
        with torch.no_grad():
            z = self.prenorm(hidden.to("cpu", torch.float64))
        return _sig((z @ self.w + self.b).clamp(-LOGIT_CLAMP, LOGIT_CLAMP))

    # the step ---------------------------------------------------------------
    def step(self, hidden, p_after, groups):
        """Score this step's rows out-of-fold, then absorb them.

        hidden: (n, H) states predicting <|prob|> under the CURRENT weights.
        p_after: (n,) targets. groups: (n,) int prompt ids.
        Returns (p (n,) out-of-fold probabilities, info dict).
        """
        import torch
        from prob_token.pt_rl_signals import CLAMP
        Z, o = self.featurize(hidden)
        y = torch.as_tensor(p_after, dtype=torch.float64).clamp(TARGET_EPS, 1 - TARGET_EPS)
        g = torch.as_tensor(groups, dtype=torch.long)
        self.lam = self._choose_lam()
        prev = self._stack(self.buf)
        uniq = torch.unique(g)
        k = max(2, min(self.folds, int(uniq.numel())))
        gen = torch.Generator().manual_seed(2000 + self.steps)
        perm = uniq[torch.randperm(uniq.numel(), generator=gen)]
        fold_of = {int(u): i % k for i, u in enumerate(perm.tolist())}
        f = torch.tensor([fold_of[int(x)] for x in g.tolist()])
        logit = torch.empty(len(y), dtype=torch.float64)
        for j in range(k):
            tr, te = f != j, f == j
            parts = [Z[tr], o[tr], y[tr]]
            if prev is not None:
                parts = [torch.cat([prev[0], Z[tr]]), torch.cat([prev[1], o[tr]]),
                         torch.cat([prev[2], y[tr]])]
            d = self._fit(*parts, self.lam)
            logit[te] = o[te] + Z[te] @ d
        p = _sig(logit.clamp(-LOGIT_CLAMP, LOGIT_CLAMP)).clamp(CLAMP, 1 - CLAMP)
        # absorb, trim, and refit the head that is saved (all rows)
        self.buf.append((Z, o, y, g))
        while sum(b[0].shape[0] for b in self.buf) > self.max_rows and len(self.buf) > 1:
            self.buf.pop(0)
        Zb, ob, yb, _ = self._stack(self.buf)
        d = self._fit(Zb, ob, yb, self.lam)
        self.w = self.w0 + d[:-1]
        self.b = self.b0 + float(d[-1]) * self._c
        self.steps += 1
        info = {
            "refit/lam": self.lam,
            "refit/buffer_rows": float(Zb.shape[0]),
            "refit/delta_norm_ratio": float(d[:-1].norm() / (self.w0.norm() + 1e-12)),
            "refit/oof_kl_mean": kl_mean(y, logit),
            "refit/prior_kl_mean": kl_mean(y, o),
        }
        return p.float(), info

    def write_head(self, head, path):
        """Write the current refit into a copy of ``head`` and save it."""
        import copy

        import torch
        h = copy.deepcopy(head).to("cpu")
        with torch.no_grad():
            h.proj.weight.copy_(self.w.reshape(1, -1).to(h.proj.weight.dtype))
            if h.proj.bias is not None:
                h.proj.bias.fill_(self.b)
        return h
