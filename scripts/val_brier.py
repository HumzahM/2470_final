#!/usr/bin/env python3
"""Brier of one eval's completions, as the RL checkpoint selection reads it.

    python scripts/val_brier.py <eval .completions.json> <baseline|prob_marker>

Prints one number. The arm's own channel is scored (text probability for the
baseline, the head's for the marker arm), and a row without one is scored at
its ``p_before`` -- the train base rate -- exactly as scripts/binary_table.py
scores the test set, so selection and result use the same rule.

Standard library only: it runs in the RL venv, inside the job.
"""
from __future__ import annotations

import json
import sys


def brier(path: str, arm: str) -> float:
    field = {"baseline": "p_text", "prob_marker": "p_native"}[arm]
    rows = json.load(open(path))["rows"]
    if not rows:
        raise SystemExit(f"FATAL: no rows in {path}")
    total = 0.0
    for r in rows:
        p = r.get(field)
        if p is None:
            p = r["p_before"]
        total += (float(p) - float(r["p_after"])) ** 2
    return total / len(rows)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(f"{brier(sys.argv[1], sys.argv[2]):.6f}")
