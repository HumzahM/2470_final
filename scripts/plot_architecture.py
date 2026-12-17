#!/usr/bin/env python3
"""Figure: the prob-token architecture as trained (minimal design, learned query).

The model reasons, <|prob|> is forced after the reasoning, and a readout head
reads the layer-L hidden state AT the marker: standardize, a linear map fit by
ridge, a sigmoid. The reward is -KL(p_after || p_hat). Two gradients: GRPO on
the reasoning tokens, and the pathwise term through the head into the model.
Writes notes/figures/architecture.{pdf,png}.
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_style import COMPACT_RC_PARAMS, WIDTH_FULL, apply_style, save_figure  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "notes/figures/architecture"
PT, GRAD, BOX, EDGE = "tab:blue", "tab:red", "0.93", "0.35"

apply_style(extra={**COMPACT_RC_PARAMS, "mathtext.fontset": "cm"})
fig, ax = plt.subplots(figsize=(WIDTH_FULL, 3.56))
ax.set_xlim(0, 14.2)
ax.set_ylim(-1.3, 5.45)
ax.axis("off")


def box(x0, y0, x1, y1, text="", fc=BOX, ec=EDGE, tc="black", lw=0.8, ls="-", **kw):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", color=tc, **kw)


def arrow(p, q, color="black", ls="-", lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


# ---- the token sequence
y0, y1 = 0.05, 0.8
box(0.2, y0, 2.45, y1, "Question, $p_{\\mathrm{before}}$,\nnews articles", fontsize=6.5)
box(2.55, y0, 5.95, y1, "Reasoning … </think>", family="monospace", fontsize=6)
box(6.05, y0, 8.1, y1, "<probability>", family="monospace", fontsize=6)
box(8.2, y0, 9.6, y1, "<|prob|>", fc="white", ec=PT, tc=PT, lw=1.4, family="monospace", fontsize=6)
xm = 8.9
# the learned query: the marker's input embedding, its own box
QFC = (0.12, 0.47, 0.71, 0.15)          # tab:blue, light
box(8.2, 0.98, 9.6, 1.42, "$q$", fc=QFC, ec=PT, tc=PT, lw=1.4, fontsize=8)
ax.text(8.1, 1.3, "Learned query", ha="right", va="center", fontsize=7, color=PT, weight="bold")
ax.text(8.1, 1.08, "Input embedding of <|prob|>, initialized from digit tokens", ha="right", va="center",
        fontsize=6, color=PT)
ax.text(9.6, y0 - 0.1, "Forced after the reasoning. $q$ is fit before RL with the\n"
        "LLM frozen, so the query learns what to attend to.",
        ha="right", va="top", fontsize=6.2, color=PT)

# ---- the model
s0, s1, xL, xR = 1.6, 4.45, 0.2, 9.6
box(xL, s0, xR, s1, fc="0.97", ec=EDGE)
for k in range(1, 6):            # none just under layer L: its label sits there
    yy = s0 + k * (s1 - s0) / 7
    ax.plot([xL + 0.1, xR - 0.1], [yy, yy], color="0.85", lw=0.5)
yLL = s0 + 0.89 * (s1 - s0)
ax.plot([xL + 0.1, xR - 0.1], [yLL, yLL], color=PT, lw=1.0, ls=(0, (3, 2)))
ax.text(xL + 0.15, yLL - 0.08, "Layer $L$ (~0.9 of the way through the model)", ha="left", va="top", color=PT, fontsize=7)
gap = (s1 - s0) / 7                        # the gridline spacing; labels sit between lines
mid = lambda k: s0 + (k + 0.5) * gap
ax.text((xL + xR) / 2 - 0.8, mid(3), "LLM", ha="center", va="center", fontsize=8, color="0.3")
ax.text((xL + xR) / 2 - 0.8, mid(2), "(Fully fine-tuned in RL)", ha="center", va="center", fontsize=8, color="0.3")
arrow((xm, y1), (xm, 0.98), color=PT, lw=1.2)
arrow((xm, 1.42), (xm, yLL - 0.06), color=PT, lw=1.2)
ax.plot([xm], [yLL], "o", ms=5, color=PT, zorder=5)
ax.text(xm - 0.15, yLL + 0.04, "$h$", ha="right", va="bottom", color=PT, fontsize=9)

# ---- the readout head, step by step
cx0, cx1 = 10.05, 14.15
box(cx0, 0.95, cx1, 4.75, fc="none", ec=PT, lw=0.8, ls="--")
ax.text((cx0 + cx1) / 2, 4.82, "Readout head: $w, b$ re-fit every step\non the policy's own states", ha="center", va="bottom",
        fontsize=6.5, color=PT)
bx0, bx1 = cx0 + 0.15, cx1 - 0.15
steps = [
    (3.95, 4.5, "Hidden state at the marker\n$h \\in \\mathbb{R}^d$ (layer $L$)"),
    (3.05, 3.6, "Standardize\n(per-channel z-score) $\\to z$"),
    (2.15, 2.7, "Linear map\n$\\ell = w^{\\top} z + b$"),
    (1.2, 1.75, "Sigmoid\n$\\hat p = \\sigma(\\ell)$"),
]
for i, (a, b, t) in enumerate(steps):
    box(bx0, a, bx1, b, t, fc="white", ec=EDGE, fontsize=6)
    if i:
        arrow(((bx0 + bx1) / 2, steps[i - 1][0]), ((bx0 + bx1) / 2, b), lw=0.8)
arrow((xm + 0.08, yLL + 0.06), (bx0, (3.95 + 4.5) / 2 + 0.06), color=PT, lw=1.2)

# ---- reward and the two gradients
rx0, rx1 = 10.55, 13.65
box(rx0, -0.35, rx1, 0.35, "Reward  $-\\mathrm{KL}(p_{\\mathrm{after}}\\,\\|\\,\\hat p)$", fc="white", ec=EDGE,
    fontsize=7)
arrow(((rx0 + rx1) / 2, 1.2), ((rx0 + rx1) / 2, 0.35))
arrow((bx0, 1.47), (xm + 0.12, yLL - 0.2), color=GRAD, ls="--", lw=1.0)
ax.text(xm - 0.2, mid(4), "Pathwise", ha="right", va="center", fontsize=6.5, color=GRAD)
ax.text(xm - 0.2, mid(3), "$\\partial\\,\\mathrm{KL}/\\partial h$", ha="right", va="center", fontsize=6.5, color=GRAD)
ax.plot([(rx0 + rx1) / 2, (rx0 + rx1) / 2], [-0.35, -0.8], color=GRAD, lw=1.0)
ax.plot([(rx0 + rx1) / 2, 2.75], [-0.8, -0.8], color=GRAD, lw=1.0)
arrow((2.75, -0.8), (2.75, y0), color=GRAD, lw=1.0)
ax.text(7.5, -0.88, "GRPO: group-relative advantage on the reasoning tokens", ha="center", va="top",
        fontsize=6.5, color=GRAD)

print("wrote", *save_figure(fig, OUT))
