"""The forecasting table: Brier (and log loss) per model x arm on the test
questions of one forecasting set (scripts/make_binary_data.py):

  --task metaculus  (default) Metaculus questions resolving on or after
                    2024-07-01, asked on or after 2023-10-01; the -mc runs of
                    pythia/slurm_base_chain.sh TASK=metaculus, RL checkpoint
                    chosen on val.
  --task binary     Kalshi + Polymarket markets resolving on or after
                    2025-12-01; the -bin runs of TASK=binary, last RL step.

Same names and seed handling as scripts/gold_table.py. Every cell is scored on
the same questions: the test rows every model's untrained eval answered. An
unparsed answer is scored as the train base rate (the eval's p_before), the
no-information forecast, and counted at the bottom.

Lower is better. Reference rows come from the questions themselves: the
constant train base rate and, on the market set, the market's own price on the
forecast date (--by-venue also splits Kalshi and Polymarket).

The head loss is not a column: the validation sweep picked coefficient 0 on
every model (2026-12-07), so "pt RL" is RL from the plain prob-token SFT.

    python scripts/binary_table.py                    # on bll01
    python scripts/binary_table.py --task binary --by-venue
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gold_table import EVALS, MODELS, SEEDS, latest, rows_of  # noqa: E402

CLIP = 1e-3
PT_EVAL = "-eveval_heldout-label-prob_marker"
TEXT_EVAL = "-eveval_heldout-label-baseline"
RL_HEAD = "-pwtc10-fm-rfc-s{s}-hrefit-fm"
DATA = "/data/lab/prob_token/data"
#: task -> (run-name suffix, test questions, the untrained eval's events tag, label)
TASKS = {
    "metaculus": ("-mc", f"{DATA}/metaculus_questions/metaculus_test.jsonl", "metaculus_test", "Metaculus"),
    "binary": ("-bin", f"{DATA}/binary_questions/questions_test.jsonl", "questions_test", "Kalshi + Polymarket"),
}


def arms(name: str, layer: int, task: str) -> dict[str, tuple[str, str, bool]]:
    suf, _, ev, _ = TASKS[task]
    a = {
        "Untrained": (f"{name}-ev{ev}-label-baseline", "p_text", True),
        "text SFT": (f"{name}-baseline-fold0{suf}{TEXT_EVAL}", "p_text", False),
        "pt SFT": (f"{name}-prob_marker-fold0{suf}{PT_EVAL}", "p_native", False),
    }
    for s in SEEDS:
        a[f"text RL s{s}"] = (f"{name}-baseline-fold0{suf}-s{s}{TEXT_EVAL}", "p_text", False)
        a[f"pt RL s{s}"] = (f"{name}-prob_marker-fold0{suf}-hL{layer}{RL_HEAD.format(s=s)}{PT_EVAL}",
                            "p_native", False)
    return a


COLUMNS = [
    ("Untrained", ["Untrained"]),
    ("text SFT", ["text SFT"]),
    ("pt SFT", ["pt SFT"]),
    ("text RL", [f"text RL s{s}" for s in SEEDS]),
    ("pt RL", [f"pt RL s{s}" for s in SEEDS]),
]


def clip(p: float) -> float:
    return min(max(p, CLIP), 1 - CLIP)


def score(evals: str, task: str, questions: dict[str, dict], venue: str | None):
    A = {m: arms(*MODELS[m], task) for m in MODELS}
    untrained = {}
    for m in A:
        path = latest(evals, A[m]["Untrained"][0])
        if path is not None:
            untrained[m] = rows_of(path)
    if not untrained:
        raise SystemExit("FATAL: no untrained binary eval yet; it defines the scored rows")
    common = set.intersection(*(set(u) for u in untrained.values()))
    if venue:
        common = {e for e in common if questions[e]["venue"] == venue}
    out, parsed = {}, {}

    def add(key, probs):
        b = ll = 0.0
        for e in common:
            p, y = probs[e], float(questions[e]["p_after"])
            b += (p - y) ** 2
            ll -= math.log(clip(p) if y == 1.0 else 1 - clip(p))
        out[key] = {"brier": b / len(common), "logloss": ll / len(common)}

    add(("reference", "base rate"), {e: float(questions[e]["p_before"]) for e in common})
    if all(questions[e].get("p_market") is not None for e in common):
        add(("reference", "market day 1"), {e: float(questions[e]["p_market"]) for e in common})
    for m in A:
        for arm, (pattern, field, prose) in A[m].items():
            rows = untrained.get(m) if arm == "Untrained" else None
            if rows is None:
                path = latest(evals, pattern)
                if path is None:
                    continue
                rows = rows_of(path)
            if not common <= set(rows):
                print(f"  skipped {m} / {arm}: {len(common - set(rows))} rows missing")
                continue
            probs, ok = {}, 0
            for e in common:
                r = rows[e]
                p = r.get(field)
                if p is None and prose:
                    p = r.get("p_prose")
                if p is None:
                    p = r["p_before"]
                else:
                    ok += 1
                probs[e] = p
            add((m, arm), probs)
            parsed[(m, arm)] = (ok, len(common))
    return out, parsed, len(common)


REFS = ("base rate", "market day 1")


def cell(res, m: str, keys: list[str]):
    got = [res[(m, k)] for k in keys if (m, k) in res]
    if not got:
        return None
    return {"brier": sum(g["brier"] for g in got) / len(got),
            "logloss": sum(g["logloss"] for g in got) / len(got),
            "seeds": len(got), "seeds_wanted": len(keys)}


def render(c) -> str:
    if c is None:
        return "—"
    tag = "" if c["seeds"] == c["seeds_wanted"] else f" ({c['seeds']}/{c['seeds_wanted']} seeds)"
    return f"{c['brier']:.4f}{tag}"


def table(res) -> str:
    lines = ["| model | " + " | ".join(c for c, _ in COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for m in MODELS:
        lines.append(f"| {m} | " + " | ".join(render(cell(res, m, keys)) for _, keys in COLUMNS) + " |")
    ref = " · ".join(f"{k}: {res[('reference', k)]['brier']:.4f}" for k in REFS if ("reference", k) in res)
    return "\n".join(lines) + f"\n\nreference -- {ref}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS), default="metaculus")
    ap.add_argument("--evals", default=EVALS)
    ap.add_argument("--questions", help="the test questions (default: the task's)")
    ap.add_argument("--by-venue", action="store_true", help="--task binary: also score Kalshi and Polymarket")
    ap.add_argument("--json", type=pathlib.Path)
    ap.add_argument("--md", type=pathlib.Path)
    a = ap.parse_args()
    if a.by_venue and a.task != "binary":
        raise SystemExit("--by-venue applies to --task binary only")
    questions = {q["event_id"]: q for q in map(json.loads, open(a.questions or TASKS[a.task][1]))}

    md, js = [], {"task": a.task}
    for venue in [None] + (["kalshi", "polymarket"] if a.by_venue else []):
        res, parsed, n = score(a.evals, a.task, questions, venue)
        title = f"Brier on {n} {venue or TASKS[a.task][3]} test questions (lower is better)"
        md.append(f"{title}\n\n{table(res)}")
        js[venue or "all"] = {"n": n, "table": {m: {c: cell(res, m, k) for c, k in COLUMNS} for m in MODELS},
                              "reference": {k: res[("reference", k)] for k in REFS if ("reference", k) in res}}
        if venue is None:
            short = {f"{m} / {arm}": v for (m, arm), v in sorted(parsed.items()) if v[0] < v[1]}
            js["unparsed"] = short
    text = "\n\n".join(md)
    print(text)
    if js.get("unparsed"):
        print("\nrows without a parsed probability (scored as the base rate):")
        for k, (ok, tot) in js["unparsed"].items():
            print(f"  {k}: {tot - ok} of {tot}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(js, indent=1) + "\n")
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text("Generated by scripts/binary_table.py.\n\n" + text + "\n")


if __name__ == "__main__":
    main()
