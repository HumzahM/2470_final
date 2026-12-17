"""The belief-updating table: KL/hold per model x arm on the gold corpus.

Every cell is the mean over the five cluster_id folds of

    sum_rows KL(p_after || p_hat) / sum_rows KL(p_after || p_before)

so 1.0 is "hold the market price" and lower is better. Each fold is scored on
the SAME rows for every cell: the fold's held-out rows (taken from the Qwen3-8B
text-SFT eval of that fold) intersected with the rows every model's untrained
eval answered. A cell missing any of those rows is skipped, not scored on fewer.

Seeded arms (RL) average the seeds' fold means. A cell that does not yet have
all 5 folds for every seed is tagged "(folds per seed of 5)" -- report it as
incomplete, never as a result.

An unanswered row (no parseable probability) is scored as hold (p_before) and
counted in the parse-rate report at the bottom; the untrained arm may also read
the prose probability, because untrained models do not use the answer tag.

    python scripts/gold_table.py                      # on bll01; reads the durable tier
    python scripts/gold_table.py --json results/gold/table.json --md results/gold/table.md
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import pathlib

EVALS = "/data/lab/prob_token/runs/eval-market"
CORPUS = "gold_h6_obvious_v5"
CLIP = 1e-3
SEEDS = (1, 2, 3)

# model -> (checkpoint name used in run tags, readout layer of the prob head)
MODELS = {
    "Qwen3-8B": ("Qwen3-8B", 32),
    "Qwen3-8B no-think": ("Qwen3-8B-nothink", 32),
    "Llama-3.1-8B": ("Llama-3.1-8B-Instruct", 28),
    "gpt-oss-20b": ("gpt-oss-20b", 21),
    "phi-4": ("phi-4", 35),
    "phi-4-reasoning": ("phi-4-reasoning", 35),
}

PT_EVAL = "-eveval_heldout-label-prob_marker"
TEXT_EVAL = "-eveval_heldout-label-baseline"
RL_HEAD = "-pwtc10-fm-rfc-s{s}-hrefit-fm"
RL_HEAD_GRPO = "-fm-rfc-s{s}-hrefit-fm"   # PW_COEF=0: no pathwise term


def arms(name: str, layer: int) -> dict[str, tuple[str, str, bool]]:
    """arm -> (eval directory pattern with {f}/{s}, probability field, may read prose)."""
    a = {
        "Untrained": (f"{name}-ev{CORPUS}-label-baseline", "p_text", True),
        "text SFT": (f"{name}-baseline-fold{{f}}{TEXT_EVAL}", "p_text", False),
        "pt SFT": (f"{name}-prob_marker-fold{{f}}{PT_EVAL}", "p_native", False),
        "pt SFT hl10": (f"{name}-prob_marker-fold{{f}}-spw10-hL{layer}-fm{PT_EVAL}", "p_native", False),
    }
    for s in SEEDS:
        a[f"text RL s{s}"] = (f"{name}-baseline-fold{{f}}-s{s}{TEXT_EVAL}", "p_text", False)
        # RL from the head-loss SFT (the default prob-token RL start)
        a[f"pt RL s{s}"] = (f"{name}-prob_marker-fold{{f}}-spw10-hL{layer}{RL_HEAD.format(s=s)}{PT_EVAL}",
                            "p_native", False)
        # RL from the plain prob-token SFT (pythia/slurm_base_chain.sh ARM=prob_marker RL=1)
        a[f"pt RL plain s{s}"] = (f"{name}-prob_marker-fold{{f}}-hL{layer}{RL_HEAD.format(s=s)}{PT_EVAL}",
                                  "p_native", False)
        # THE MINIMAL DESIGN (slurm_base_chain.sh DESIGN=minimal): no SFT for
        # either arm (-nosft); the marker arm RLs from the untrained model with
        # <|prob|> added, its head a ridge probe on that model's states
        a[f"text RL nosft s{s}"] = (f"{name}-baseline-fold{{f}}-nosft-s{s}{TEXT_EVAL}", "p_text", False)
        a[f"pt RL nosft s{s}"] = (f"{name}-prob_marker-fold{{f}}-nosft-hL{layer}{RL_HEAD.format(s=s)}{PT_EVAL}",
                               "p_native", False)
        # THE LEARNED-QUERY READOUT (READ_AT=marker, 2026-12-14): the head
        # reads the state AT <|prob|>; -q = its embedding fitted as a query first
        for q in ("", "-q"):
            k = "q" if q else ""
            a[f"pt RL on{k} s{s}"] = (
                f"{name}-prob_marker-fold{{f}}-nosft{q}-hL{layer}on{RL_HEAD.format(s=s)}{PT_EVAL}", "p_native", False)
            a[f"pt RL on{k} grpo s{s}"] = (
                f"{name}-prob_marker-fold{{f}}-nosft{q}-pw0-hL{layer}on{RL_HEAD_GRPO.format(s=s)}{PT_EVAL}",
                "p_native", False)
        # the same, GRPO only (slurm_base_chain.sh PW_COEF=0)
        a[f"pt RL nosft grpo s{s}"] = (
            f"{name}-prob_marker-fold{{f}}-nosft-pw0-hL{layer}{RL_HEAD_GRPO.format(s=s)}{PT_EVAL}", "p_native", False)
    return a


# DESIGN=minimal, the headline from 2026-12-14: neither arm is SFT'd, so both
# RL from the Untrained column's model.
COLUMNS_MINIMAL = [
    ("Untrained", ["Untrained"]),
    ("text RL", [f"text RL nosft s{s}" for s in SEEDS]),
    ("pt RL GRPO only", [f"pt RL nosft grpo s{s}" for s in SEEDS]),
    ("pt RL", [f"pt RL nosft s{s}" for s in SEEDS]),
]

# The learned-query readout: the head reads AT <|prob|> (--design query);
# "q" = the marker's embedding fitted as a query before RL.
COLUMNS_QUERY = [
    ("Untrained", ["Untrained"]),
    ("text RL", [f"text RL nosft s{s}" for s in SEEDS]),
    ("pt RL query GRPO only", [f"pt RL onq grpo s{s}" for s in SEEDS]),
    ("pt RL query", [f"pt RL onq s{s}" for s in SEEDS]),
    ("pt RL at-marker (init query)", [f"pt RL on s{s}" for s in SEEDS]),
]

# DESIGN=full: both arms SFT on the whole chain (the table before 2026-12-13).
COLUMNS = [
    ("Untrained", ["Untrained"]),
    ("text SFT", ["text SFT"]),
    ("pt SFT", ["pt SFT"]),
    ("pt SFT hl10", ["pt SFT hl10"]),
    ("text RL", [f"text RL s{s}" for s in SEEDS]),
    ("pt RL", [f"pt RL s{s}" for s in SEEDS]),
    ("pt RL plain", [f"pt RL plain s{s}" for s in SEEDS]),
]


def kl(y: float, p: float) -> float:
    y = min(max(y, CLIP), 1 - CLIP)
    p = min(max(p, CLIP), 1 - CLIP)
    return y * math.log(y / p) + (1 - y) * math.log((1 - y) / (1 - p))


def latest(evals: str, pattern: str) -> str | None:
    """Newest completed eval (highest job id) of a run that carries p_after."""
    files = sorted(glob.glob(f"{evals}/{pattern}/*/*.completions.json"),
                   key=lambda s: int(s.split("/")[-2]))
    files = [x for x in files if "p_after" in json.load(open(x))["rows"][0]]
    return files[-1] if files else None


def rows_of(path: str) -> dict:
    return {r["event_id"]: r for r in json.load(open(path))["rows"]}


def score(evals: str):
    A = {m: arms(*spec) for m, spec in MODELS.items()}
    untrained = {}
    for m in A:
        path = latest(evals, A[m]["Untrained"][0])
        if path is None:
            raise SystemExit(f"FATAL: no untrained eval for {m}; every fold is scored on its rows")
        untrained[m] = rows_of(path)
    common = set.intersection(*(set(u) for u in untrained.values()))

    ratios: dict[tuple[str, str], list[float]] = {}
    parsed: dict[tuple[str, str], list[int]] = {}
    for f in range(5):
        anchor = latest(evals, A["Qwen3-8B"]["text SFT"][0].format(f=f))
        if anchor is None:
            raise SystemExit(f"FATAL: fold {f} has no Qwen3-8B text-SFT eval to define its rows")
        fold = set(rows_of(anchor)) & common
        for m in A:
            for arm, (pattern, field, prose) in A[m].items():
                if arm == "Untrained":
                    rows = untrained[m]
                else:
                    path = latest(evals, pattern.format(f=f))
                    if path is None:
                        continue
                    rows = rows_of(path)
                if not fold <= set(rows):
                    print(f"  skipped {m} / {arm} / fold {f}: {len(fold - set(rows))} rows missing")
                    continue
                num = den = 0.0
                ok = 0
                for e in fold:
                    r = rows[e]
                    p = r.get(field)
                    if p is None and prose:
                        p = r.get("p_prose")
                    if p is None:
                        p = r["p_before"]
                    else:
                        ok += 1
                    num += kl(r["p_after"], p)
                    den += kl(r["p_after"], r["p_before"])
                ratios.setdefault((m, arm), []).append(num / den)
                c = parsed.setdefault((m, arm), [0, 0])
                c[0] += ok
                c[1] += len(fold)
    return ratios, parsed


def cell(ratios, m: str, keys: list[str]) -> dict | None:
    per_seed = [ratios[(m, k)] for k in keys if (m, k) in ratios]
    if not per_seed:
        return None
    folds = [len(v) for v in per_seed]
    mean = sum(sum(v) / len(v) for v in per_seed) / len(per_seed)
    complete = min(folds) == 5 and len(per_seed) == len(keys)
    return {"mean": mean, "folds_per_seed": folds, "seeds": len(per_seed),
            "seeds_wanted": len(keys), "complete": complete}


def render(c: dict | None) -> str:
    if c is None:
        return "—"
    if c["complete"]:
        return f"{c['mean']:.3f}"
    tag = "/".join(str(x) for x in c["folds_per_seed"]) + " of 5 folds"
    if c["seeds_wanted"] > 1:
        tag += f", {c['seeds']}/{c['seeds_wanted']} seeds"
    return f"{c['mean']:.3f} ({tag})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evals", default=EVALS)
    ap.add_argument("--json", type=pathlib.Path)
    ap.add_argument("--md", type=pathlib.Path)
    ap.add_argument("--design", choices=("query", "minimal", "full"), default="query",
                    help="query: pt reads AT <|prob|> (default); minimal: no SFT, reads before it; full: both arms SFT on the chain")
    args = ap.parse_args()
    cols = {"query": COLUMNS_QUERY, "minimal": COLUMNS_MINIMAL, "full": COLUMNS}[args.design]

    ratios, parsed = score(args.evals)
    table = {m: {col: cell(ratios, m, keys) for col, keys in cols} for m in MODELS}

    lines = ["| model | " + " | ".join(c for c, _ in cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for m in MODELS:
        lines.append(f"| {m} | " + " | ".join(render(table[m][c]) for c, _ in cols) + " |")
    md = "\n".join(lines)
    print(md)
    short = {f"{m} / {a}": v for (m, a), v in sorted(parsed.items()) if v[0] < v[1]}
    if short:
        print("\nrows without a parsed probability (scored as hold):")
        for k, (ok, n) in short.items():
            print(f"  {k}: {n - ok} of {n}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"table": table, "unparsed": short}, indent=1) + "\n")
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(f"KL/hold on gold_h6_obvious_v5 ({args.design} design), mean over 5 cluster_id folds "
                           "(lower is better; 1.0 = hold). Generated by scripts/gold_table.py.\n\n"
                           + md + "\n")


if __name__ == "__main__":
    main()
