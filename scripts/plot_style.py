"""Shared paper plotting style, taken from market-jepa/plots/style.py.

Only the style pieces (rcParams, widths, save_figure); the W&B helpers there
have no use here. Keep in step with that file so figures across both papers
render the same way.
"""
from __future__ import annotations

from pathlib import Path

# Fix only the width so fonts render at the same point size across figures.
WIDTH_FULL: float = 7.0   # spans the full text width
WIDTH_HALF: float = 3.5   # wrapped / two-per-row

RC_PARAMS = {
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
}

# Smaller fonts for compact figures (half-width, or several panels per row).
COMPACT_RC_PARAMS = {
    "font.size": 8,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
}


def apply_style(extra: dict | None = None) -> None:
    """Apply the shared rcParams. Pass `extra` to override/add keys."""
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC_PARAMS)
    if extra:
        plt.rcParams.update(extra)


def save_figure(fig, path, *, dpi: int = 300, formats=("png", "pdf"),
                bbox_inches: str = "tight", pad_inches: float = 0.05) -> list[Path]:
    """Save `fig` once per format at a consistent DPI; the suffix on `path` is ignored."""
    base = Path(path).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in formats:
        p = base.with_suffix(f".{fmt}")
        fig.savefig(p, dpi=dpi, bbox_inches=bbox_inches, pad_inches=pad_inches)
        out.append(p)
    return out
