"""One home for the probability algebra, and for the ranges it is clamped to.

WHY THIS EXISTS
---------------
``logit`` and ``sigmoid`` were defined in four files, ``snap`` in two, and the
emitted-value grid in two -- and the duplicated grid is what went stale: the
measured 25-value list landed in ``edge_sensitivity`` while
``blf_sensitivity`` kept a reconstruction, which overstated a headline number
by a factor of two until someone compared them.

Worse, the clamps disagreed. An audit on 2026-10-14 found four different
floors in use:

    0.01    data/prob_input.py        tied to the 2-decimal display
    1e-4    belief_loop_run.py        the Fourier encoder's real range
            blf_sensitivity.py
    1e-6    forecaster_sigma.py       numerical safety
            anchor_distortion.py
            canonicalize.py
    1e-9    edge_sensitivity.py       inline in kelly_growth

Every one is defensible where it sits and none is interchangeable with
another. The whole argument of this project lives in the tails, and a 1e-9
floor against a 1e-4 floor changes log-odds by more than five nats -- so two
results computed under different clamps are not on the same scale even when
they look like they are.

THE TWO QUANTITIES, NAMED APART
-------------------------------
They were being conflated because they share a shape. They are not the same
thing:

``REPRESENTABLE_FLOOR`` is a property of the CHANNEL -- the smallest
probability the system can actually carry. Upstream reads a literal ``0.0`` as
a parse failure and the Fourier encoder's representable range starts at
3.35e-04, so ``prob_token.upstream_bridge.representable`` fixes the usable
band at four decimals. Clamping here is a MODELLING choice: it says the native
readout is not infinitely precise, and it is what stops a simulation handing
the native arm a free win in the one regime being measured.

``NUMERIC_EPS`` is a property of FLOATING POINT -- far below anything the
channel can express, present only so ``log(0)`` does not appear. Clamping here
is not a modelling choice and must never be read as one.

Use ``REPRESENTABLE_FLOOR`` when asking what a channel can say. Use
``NUMERIC_EPS`` when scoring numbers that are already given.
"""

from __future__ import annotations

import math

__all__ = [
    "NUMERIC_EPS",
    "OPERATING_DECIMALS",
    "REPRESENTABLE_FLOOR",
    "REPRESENTABLE_DECIMALS",
    "clamp",
    "logit",
    "sigmoid",
    "snap",
    "grid_decimals",
]

#: Floating-point guard. Not a statement about any channel.
NUMERIC_EPS = 1e-6

#: Decimals the serialisation carries, matching
#: ``upstream_bridge.representable``'s definition of the usable band.
REPRESENTABLE_DECIMALS = 4

#: The precision the EXPERIMENT operates at, which is not the precision the
#: serialisation can carry.
#:
#: Three decimals, settled during the reset: at 3dp a finer channel recovers
#: 99.9% of a 1% edge and forces no >1% shift on any of 1,928 real market
#: prices, so the single-pass arms could not have differed. REPRESENTABLE_
#: DECIMALS is 4 and describes what the FORMAT will survive; this describes
#: what the arms are trained and scored at. Keeping them apart is deliberate:
#: a single number serving both roles is how the warm start came to be built
#: at 4dp while every other stage of the reset used 3.
OPERATING_DECIMALS = 3

#: The smallest probability the system can carry: upstream reads a literal 0.0
#: as a parse failure and the Fourier encoder starts at 3.35e-04, so the band
#: is [1e-4, 1-1e-4]. A MODELLING choice, deliberately coarser than
#: NUMERIC_EPS.
REPRESENTABLE_FLOOR = 10.0 ** -REPRESENTABLE_DECIMALS


def clamp(p: float, floor: float = NUMERIC_EPS) -> float:
    """``p`` confined to ``[floor, 1 - floor]``.

    ``floor`` is explicit at every call site on purpose. A default that
    silently applied the channel's floor to a scoring function is how the
    1e-9/1e-4 split arose in the first place.
    """
    return min(max(float(p), floor), 1.0 - floor)


def logit(p: float, floor: float = NUMERIC_EPS) -> float:
    q = clamp(p, floor)
    return math.log(q / (1.0 - q))


def sigmoid(x: float, floor: float = NUMERIC_EPS) -> float:
    """Inverse of :func:`logit`, saturating to the same band.

    Saturation matters as much as the clamp: without it a long confident
    trajectory reaches exactly 1.0 and the next ``logit`` divides by zero,
    which is how ``blf_sensitivity`` crashed at evidence scale 1.5 and T=40 --
    inside the regime being measured rather than outside it.
    """
    if x > 700:
        return 1.0 - floor
    if x < -700:
        return floor
    return 1.0 / (1.0 + math.exp(-x))


def snap(p: float, grid: list[float] | None,
         floor: float = REPRESENTABLE_FLOOR) -> float:
    """Nearest value a channel can express. ``None`` means the native readout.

    ``None`` is clamped rather than returned untouched, because the native
    channel is bounded too -- see ``REPRESENTABLE_FLOOR``.
    """
    if grid is None:
        return clamp(p, floor)
    return min(grid, key=lambda g: abs(g - p))


def grid_decimals(decimals: int) -> list[float]:
    """Every value expressible at ``decimals`` places, endpoints excluded.

    Endpoints are excluded because upstream treats a literal 0.0 as a parse
    failure, so a grid containing it would let a channel "express" a value the
    scorer rejects.
    """
    step = 10.0 ** -decimals
    n = int(round(1.0 / step))
    return [round(step * k, decimals) for k in range(1, n)]
