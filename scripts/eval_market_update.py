#!/usr/bin/env python3
"""Can an arm update a market price given the news that moved it?

Each example is a real prediction-market jump: the question, the price at
time t, the Reuters stories published in (t, t+h], and as the target the
price actually realised at t+h.

WHY THIS AND NOT THE SYNTHETIC BELIEF TASK. The synthetic one states the
likelihood ratio in the prompt, so it is arithmetic with every input given --
the text baseline reaches MAE 0.008 on it and no representation can beat
that by much. Here the target is a CONTINUOUS market price. The text channel
clusters on round numbers (~21 distinct values across 7,935 forecasts, a
third of the mass on one), and against a continuous target that clustering is
an error floor the native channel does not have. It is one update, so none of
the multi-step accumulation machinery is needed.

This plays to the native channel's strength ON PURPOSE, and the writeup
should say so: it measures whether an arm can NAME a number precisely, which
is the project's claim. It is not evidence of better reasoning about
evidence. The ranking check below is the partial answer to that -- if the
marker arm only writes numbers better, its ORDERING of events will not
improve, and Spearman will show it.

BOTH ARMS GET THE SAME PROMPT. Only the output format differs, which is how
the arms were trained: the baseline writes a decimal, the marker emits
<|prob|> and the head is read. Changing the input too would confound the
readout with the prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from prob_token.scoring import (  # noqa: E402
    MIN_MARKER_POSITION,
    reasoning_stats,
    head_norm,
    is_degenerate,
    parse_text,
    parse_stated_probability,
    summarise,
)
from prob_token.scoring import kl_bernoulli  # noqa: E402
from prob_token.pt_rl_signals import (ANSWER_TAG, answer_style, ban_marker,  # noqa: E402
                                       marker_ban_params, stop_after_think)
from prob_token.infer_readout import (load_head, marker_id,  # noqa: E402
                                      read_probabilities)
from market_clusters import signature  # noqa: E402



#: Reserved key for run metadata in the summary dict. Everything else in
#: that dict is a per-CHANNEL result, and the report loop assumes so.
RUN_META = "_run"
#: Top-level summary keys that are NOT a scored channel. format_report
#: iterates the summary and every other entry must be a summarise()
#: dict, so anything added beside the channels has to be named here.
#: "reasoning" cost job 309797 its report: 2,000 rows generated, the
#: stats printed, then KeyError: 'format_fail' in the table loop.
NON_CHANNEL = frozenset({RUN_META, "reasoning"})



# The prompt now lives in src/data/market_prompt.py, so the RL data
# module renders the IDENTICAL string. Re-exported here because this
# module's own callers and tests refer to these names.
from data.market_prompt import (  # noqa: E402
    ASK_KINDS,
    BASELINE_INSTRUCTION,
    CRITERIA_CHARS,
    MARKER_INSTRUCTION,
    TEMPLATE,
    PROMPT_VARIANTS,
    build_prompt,
    instruction_for,
    render_prior,
)


def rank_correlation(pred, target):
    """Spearman without scipy: does the arm ORDER the events correctly?

    MAE rewards writing a precise number. This asks whether the arm knows
    which markets moved further, which a better number-writer alone would
    not improve. Reported beside MAE so the two claims stay separable.
    """
    n = len(pred)
    if n < 3:
        return None
    def ranks(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    rp, rt = ranks(pred), ranks(target)
    mp, mt = sum(rp) / n, sum(rt) / n
    num = sum((a - mp) * (b - mt) for a, b in zip(rp, rt))
    den = (sum((a - mp) ** 2 for a in rp) * sum((b - mt) ** 2 for b in rt)) ** 0.5
    return round(num / den, 4) if den else None


def format_report(summary: dict) -> str:
    """The results table, as a string.

    Pulled out of ``main`` so it can be tested without a GPU. It was inline,
    and a run-metadata entry added at the top level of ``summary`` made the
    channel loop raise

        AttributeError: 'int' object has no attribute 'get'

    AFTER 35 minutes of generation had completed (job 294772). A reporting
    path that only runs at the end of an expensive job needs to be callable
    on its own.
    """
    lines = [
        f"\n{'channel':>8} {'n':>5} {'fmtfail':>8} {'MAE':>8} "
        f"{'MAE(hold)':>10} {'KL':>8} {'KL(hold)':>9} {'KL/hold':>8} "
        f"{'distinct':>9} {'near.1':>7} {'rho':>7}"
    ]
    for name, d in summary.items():
        if name in NON_CHANNEL or not isinstance(d, dict):
            continue
        if not d.get("n"):
            lines.append(f"{name:>8}  nothing readable")
            continue
        kl_hold = d.get("kl_if_unchanged")
        ratio = (d["kl"] / kl_hold) if kl_hold else float("nan")
        lines.append(
            f"{name:>8} {d['n']:>5} {d['format_fail']:>7.1%} {d['mae']:>8.4f} "
            f"{d.get('mae_if_unchanged', float('nan')):>10.4f} "
            f"{d.get('kl', float('nan')):>8.4f} "
            f"{kl_hold if kl_hold is not None else float('nan'):>9.4f} "
            f"{ratio:>8.3f} "
            f"{d['distinct']:>9} {d['near_tenth']:>6.1%} "
            f"{str(d.get('spearman')):>7}")
    meta = summary.get(RUN_META) or {}
    if meta.get("n_truncated"):
        lines.append(
            f"\n  {meta['n_truncated']} completions hit the "
            f"{meta.get('max_new_tokens')}-token cap with no EOS; a truncated "
            "row cannot carry its answer, so it is a BUDGET failure rather "
            "than a format one.")
    lines.append("\n  MAE(hold) is the do-nothing baseline: keep the prior "
                 "unchanged.")
    lines.append("  An arm that cannot beat it has not updated on the news "
                 "at all.")
    lines.append("  KL/hold is the same comparison on the odds scale, which "
                 "is the one to read: MAE")
    lines.append("  charges the same for a 0.10 miss at p=0.05 as at p=0.45 "
                 "and KL charges 2.5x more")
    lines.append("  at the edge. Under 1.000 beats doing nothing.")
    return "\n".join(lines)


def _force_all(a, completions, tok=None):
    """End every completion at a forced <|prob|> (pt_rl_signals), as the RL
    rollouts do, and record how each one ended."""
    import collections

    from prob_token.pt_rl_signals import answer_style, force_marker_text
    reasons = "think" if tok is None else answer_style(tok)
    out, kinds = [], collections.Counter()
    for c in completions:
        c2, k = force_marker_text(c, reasons)
        out.append(c2)
        kinds[k] += 1
    a._forced = dict(kinds)
    print(f"  forced marker: {dict(kinds)}", flush=True)
    return out


def _score_and_report(a, events, prompts, completions, truncated, target,
                      prior, tok, model, is_marker, head, mid,
                      sample_probs=None) -> int:
    """Turn completions into metrics. Shared by generation and re-scoring.

    Pulled out so --from-completions runs the identical scoring rather than a
    second implementation of it -- a re-score that differs from the original
    scoring measures a different thing and is worse than no re-score.
    """
    summary = {RUN_META: {"n_truncated": truncated,
                          "forced": getattr(a, "_forced", None),
                          "max_new_tokens": a.max_new_tokens,
                          "chat_template": not a.no_chat_template}}
    # REASONING AND MARKER POSITION, printed before any Brier. A marker that
    # never leaves the first few response tokens makes every rollout in a
    # GRPO group read the same hidden state, so the arm cannot learn however
    # good its reward curve looks -- notes/rl_invalidated_no_reasoning.md.
    rstats = reasoning_stats(completions, tok)
    summary["reasoning"] = rstats
    print(f"reasoning: {rstats}")
    if rstats.get("gradient_dead"):
        print(f"  WARNING: median marker position "
              f"{rstats.get('marker_pos_median')} < {MIN_MARKER_POSITION}: "
              "RL from this checkpoint has no policy gradient at the marker.")

    idx_text = [(i, parse_text(c)) for i, c in enumerate(completions)]
    tp = [(v, target[i]) for i, v in idx_text if v is not None]
    summary["text"] = summarise(tp, len(events))
    if tp:
        summary["text"]["spearman"] = rank_correlation(
            [v for v, _ in tp], [t for _, t in tp])
        # The baseline a reviewer will ask about: just repeat the prior.
        summary["text"]["mae_if_unchanged"] = round(
            sum(abs(prior[i] - target[i]) for i, v in idx_text
                if v is not None) / len(tp), 5)
        # AND IN KL, on the same rows. MAE charges the same for a 0.10 miss
        # at p=0.05 as at p=0.45; KL charges 2.5x more at the edge. Every
        # prompt variant beat this baseline by at most 0.0008 MAE and all of
        # them lost to it under KL, so the two are not interchangeable and
        # the table has to show both.
        summary["text"]["kl_if_unchanged"] = round(
            sum(kl_bernoulli(target[i], prior[i]) for i, v in idx_text
                if v is not None) / len(tp), 5)

    # THE PROSE CHANNEL: the number the chain ARGUED ITS WAY TO, wherever it
    # sits. parse_text above demands the answer span, so on the marker arm it
    # reads nothing -- job 310132 reported text format_fail 99.4% (9 of 1615)
    # while 75.4% of those same completions state a probability in words.
    # That is not a measurement of the arm, it is a measurement of the regex,
    # and with the text column empty the only number left was the head's, so
    # there was nothing to check the head AGAINST. Scored for both arms, out
    # of the same completions, at no generation cost.
    idx_prose = [(i, parse_stated_probability(c))
                 for i, c in enumerate(completions)]
    pp = [(v, target[i]) for i, v in idx_prose if v is not None]
    summary["prose"] = summarise(pp, len(events))
    if pp:
        summary["prose"]["spearman"] = rank_correlation(
            [v for v, _ in pp], [t for _, t in pp])
        summary["prose"]["mae_if_unchanged"] = round(
            sum(abs(prior[i] - target[i]) for i, v in idx_prose
                if v is not None) / len(pp), 5)
        summary["prose"]["kl_if_unchanged"] = round(
            sum(kl_bernoulli(target[i], prior[i]) for i, v in idx_prose
                if v is not None) / len(pp), 5)

    native = [None] * len(completions)
    if is_marker:
        if model is not None and next(model.parameters()).device.type != "cuda":
            model = model.to("cuda")
        dump_layers = tuple(int(x) for x in a.dump_layers.split(",") if x.strip()) \
            if a.dump_states else ()
        dumped: list = []
        native = read_probabilities(model, tok, prompts, completions, mid,
                                    head, batch_size=4,
                                    dump_layers=dump_layers, dump=dumped if dump_layers else None)
        if dump_layers:
            # the states the head read at eval, at several depths, for a head
            # fitted AFTER training (head_probe_study.py own)
            pathlib.Path(a.dump_states).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"layers": list(dump_layers),
                        "event_id": [e.get("event_id", e.get("market_id")) for e in events],
                        "cluster_id": [e.get("cluster_id") for e in events],
                        "p_before": [float(e["p_before"]) for e in events],
                        "p_after": [float(e["p_after"]) for e in events],
                        "X": dumped}, a.dump_states)
            print(f"dumped marker states at layers {list(dump_layers)} -> {a.dump_states}")
        np_ = [(v, target[i]) for i, v in enumerate(native) if v is not None]
        summary["native"] = summarise(np_, len(events))
        if np_:
            summary["native"]["spearman"] = rank_correlation(
                [v for v, _ in np_], [t for _, t in np_])
            summary["native"]["mae_if_unchanged"] = round(
                sum(abs(prior[i] - target[i])
                    for i, v in enumerate(native) if v is not None) / len(np_), 5)
            summary["native"]["kl_if_unchanged"] = round(
                sum(kl_bernoulli(target[i], prior[i])
                    for i, v in enumerate(native) if v is not None) / len(np_), 5)

    print(format_report(summary))

    # REWRITE THE SIDECAR WITH THE PER-ROW PREDICTIONS. Without this the
    # marker arm's rows are unreadable to any later analysis: it emits
    # <probability><|prob|></probability>, so there is no number in the text
    # and the native value lives only in the head's output. 295270 saved 112
    # completions that the paired comparison could not score at all.
    if a.out:
        raw = a.out.with_suffix(".completions.json")
        rows = []
        for i, e in enumerate(events):
            rows.append({
                "event_id": e.get("event_id", e.get("market_id")),
                "p_before": e["p_before"], "p_after": e["p_after"],
                "completion": completions[i],
                # Whichever channel this arm answers on. None means the row
                # was a format or budget failure, which must stay
                # distinguishable from a confident 0.0.
                "p_text": idx_text[i][1],
                # The chain's own stated number, which is the only channel
                # that survives a truncated answer span.
                "p_prose": idx_prose[i][1],
                "p_native": (native[i] if is_marker else None),
                # Every parsed sample when --samples > 1, else absent. The
                # list keeps its Nones: a sample that failed to parse is not
                # the same as one that answered p_before, and an aggregate
                # that silently drops them is averaging a different number
                # of draws per row without saying so.
                **({"p_samples": sample_probs[i]}
                   if sample_probs is not None else {}),
            })
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps({
            "model": a.model, "arm": a.arm, "events": str(a.events),
            "max_new_tokens": a.max_new_tokens,
            "max_news": a.max_news, "body_chars": a.body_chars,
            # THE PROMPT CONDITION, in the file itself. A sweep writes one
            # of these per cell and the directory name is the only other
            # record; a sidecar that cannot say which prompt produced it is
            # unusable the moment the paths are tidied.
            "ask": a.ask, "prompt_variant": a.prompt_variant,
            "chat_template": not a.no_chat_template,
            "n_truncated": truncated, "rows": rows}, indent=1))
        print(f"  completions + predictions -> {raw}")

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(
            {"config": vars(a) | {"out": str(a.out)}, "summary": summary,
             "sample": [{"prompt": prompts[0][:1500],
                         "completion": completions[0][:600],
                         "prior": prior[0], "target": target[0]}]},
            indent=1, default=str))
        print(f"\nwrote {a.out}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--allow-diverged-head", action="store_true",
                   help="score a checkpoint whose refit head has "
                        "blown up. Only for characterising the "
                        "divergence itself.")
    p.add_argument("--arm", required=True,
                   choices=("baseline", "prob_marker", "prob_marker_shared"))
    p.add_argument("--events", default="data/market_moves/events_with_news.jsonl")
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--n", type=int, default=0, help="0 = all")
    p.add_argument("--max-news", type=int, default=8)
    # "none" is the condition every existing number was measured under, so it
    # is the default and it renders byte-identically -- a test in
    # tests/test_market_prompt.py holds that. "anchor" adds one clause
    # telling the model that prices usually move little, aimed at the
    # measured defect: the update is directionally informative and ~4x too
    # large (notes/market_benchmark_audit.md).
    # A SEPARATE AXIS FROM --prompt-variant. The variants are advice about
    # how far to move a price; this changes the QUANTITY asked for. Keeping
    # them apart is what makes ask x variant a readable 2x2 instead of one
    # 20-way sweep -- and "price" renders byte-identically, so every number
    # already in notes/ stays the default condition.
    p.add_argument("--ask", default="price", choices=ASK_KINDS,
                   help="price: what the market price was at t+h (the "
                        "original). event: the probability the question "
                        "resolves Yes. The TARGET is p_after either way, so "
                        "`event` scores a belief against a market revision "
                        "-- a win means the framings agree more, not that "
                        "the forecast is better")
    p.add_argument("--prompt-variant", default="none",
                   choices=PROMPT_VARIANTS,
                   help="none reproduces every earlier number; anchor adds "
                        "the move-size clause")
    p.add_argument("--oracle-direction", action="store_true",
                   help="DIAGNOSTIC, NOT A BENCHMARK. Tells the model which "
                        "way the price actually moved, derived from p_after "
                        "-- the target. Isolates magnitude skill from "
                        "direction error, and every number from such a run "
                        "carries the appendix star permanently. Rows with an "
                        "exactly flat move are DROPPED, since they have no "
                        "direction to give.")
    # 2000, not 300. Measured on built events, a prompt at this setting runs
    # ~840 tokens at the 95th percentile against the 4,096 the arms were
    # trained with, so there is no reason to starve the model of the article
    # text. 300 was the fourth truncation layer found in one session, after
    # the news index at 600, stage 1 at 1,200, and the criteria at 600 --
    # and this is the one the MODEL sees, so it bounded the measurement
    # itself. Both arms get the identical setting, which is what keeps the
    # comparison fair.
    p.add_argument("--body-chars", type=int, default=2000)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--samples", type=int, default=1,
                   help="draw K completions per event and record EVERY "
                        "parsed probability in the sidecar as p_samples. "
                        "p_text stays the FIRST sample, so one run yields "
                        "both the single-sample condition and the "
                        "mean-of-K (self-consistency) condition, paired on "
                        "identical rows. Requires --temperature > 0.")
    # 4096, not 512. The arms were RL-trained with
    # data.max_response_length=8192 and reason at length before emitting the
    # answer, so a 512-token cap truncates most rows before the probability
    # is ever written.
    # 8192 = data.max_response_length, what the arms were trained with.
    # At 4096 the baseline lost 14 of 112 rows and the marker 22, and in both
    # runs EVERY unparseable row was a truncation rather than a malformed
    # answer -- so the cap was the only remaining format failure.
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--no-chat-template", action="store_true",
                   help="tokenise the raw prompt (pre-2026-10-31 behaviour)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    # RE-SCORE a saved generation instead of regenerating. The sidecar exists
    # so a scoring bug costs the scoring, not the 70 minutes of H200 time --
    # but that is only true if it can actually be re-scored. Job 295270's
    # sidecar held completions with no native value, and the marker arm's
    # completions are NOT text-parseable (it emits <probability><|prob|>
    # </probability>, with no number in the text), so the paired comparison
    # could not read it at all. The forward pass the readout needs is far
    # cheaper than the autoregressive loop that produced it.
    # DEFAULT vllm. It was "hf", which only the launcher overrode, so a
    # direct invocation silently took the 17h20m path -- and the launcher
    # setting BACKEND=vllm made that invisible in every job that mattered.
    # Every generation in this project runs on vLLM; hf stays reachable
    # for the case where a head must be in the engine, not as the default.
    p.add_argument("--backend", choices=("vllm", "hf"), default="vllm",
                   help="hf uses model.generate -- 17h20m for 1,711 rows, "
                        "because batch_size=8 with left padding and an "
                        "8192-token cap has every batch run to its longest "
                        "member. vllm is 20-30x faster and needs no head in "
                        "the engine, since the readout is already a separate "
                        "forward pass.")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-frac", type=float, default=0.85)
    p.add_argument("--resume-from", default="",
                   help="a .completions.json from a killed run; its rows are "
                        "reused and only the rest are generated. The arm and "
                        "the token cap must match, or the reused rows would "
                        "answer a different question or carry a different "
                        "truncation rate.")
    p.add_argument("--progress-every", type=int, default=5,
                   help="batches between progress lines. The default loop "
                        "printed nothing for over four hours.")
    p.add_argument("--checkpoint-every", type=int, default=20,
                   help="batches between partial saves; 0 disables. The file "
                        "is the one --resume-from reads.")
    p.add_argument("--force-marker", action="store_true",
                   help="marker arm: stop at <probability>, or 16 tokens before "
                        "the cap, and append the marker (as PT_FORCE_MARKER does "
                        "in RL); every row is then read by the head")
    p.add_argument("--dump-states", default="",
                   help="marker arm: save the state predicting each row's marker "
                        "at --dump-layers to this .pt (for a post-training head fit)")
    p.add_argument("--dump-layers", default="",
                   help="comma-separated hidden_states depths for --dump-states")
    p.add_argument("--head-file", default="",
                   help="the head to read, by name in the model dir "
                        "(default: the first prob_head*.pt, i.e. prob_head.pt)")
    p.add_argument("--from-completions", default="",
                   help="re-score a saved .completions.json, no generation")
    p.add_argument("--held-out-against", default="",
                   help="the RL TRAINING events. Every question cluster in "
                        "that file is refused here, so the headline number "
                        "cannot be measured on anything the arm trained on.")
    a = p.parse_args(argv)

    events = [json.loads(l) for l in open(a.events)]
    # IS THIS ACTUALLY HELD OUT? Asked because the default --events used to be
    # data/market_moves/events_selected.jsonl, the 1,711-event file this
    # project started from, while RL trains on the 44,352-event earlier half
    # of the 92,428-event scaled set. Those two files were built from the same
    # source months apart and nothing related them, so pointing the headline
    # eval at the old one would have scored the arms partly on their own
    # training data -- and produced a number that looks exactly like the one
    # wanted. Polymarket lists serial variants of the same question, which is
    # why the unit is the CLUSTER and not the event or the date:
    # scripts/split_events.py purges clusters that span the cut for the same
    # reason, and this is the same check applied at scoring time.
    #
    # THE UNIT IS THE QUESTION SIGNATURE, NOT THE cluster_id STRING. The id
    # was built from abs(hash(sig)) until market_clusters.cluster_id landed,
    # and str.__hash__ is salted per interpreter -- so two files built in two
    # processes had disjoint id spaces and this comparison matched NOTHING.
    # It printed "held out: 0 of 3,523 events" for a file that was 1,908
    # events over 790 TRAINING clusters by question text, i.e. it passed the
    # exact leak it exists to catch. Signatures are derived from the question
    # alone, so they join across builds whatever the id salt was.
    if a.held_out_against:
        trained = {signature(json.loads(l).get("question"))
                   for l in open(a.held_out_against)}
        trained.discard("")
        before = len(events)
        leaked = [e for e in events
                  if signature(e.get("question")) in trained]
        if leaked:
            ids = sorted({e.get("cluster_id") for e in leaked})
            print(f"FATAL: {len(leaked)} of {before} events belong to "
                  f"{len(ids)} clusters the arm trained on, e.g. {ids[:5]}.")
            print("  This is not a held-out measurement. Use the test half "
                  "from scripts/split_events.py.")
            return 1
        print(f"held out: 0 of {before} events share a question with the "
              f"{len(trained):,} trained clusters in "
              f"{pathlib.Path(a.held_out_against).name}")
    # STRIDED, for the reason the validation set in make_market_data.py is:
    # the events are chronological, so the first 2,000 of 23,107 is the
    # earliest four days of a five-month window, and that slice carried a
    # do-nothing Brier 47% above the full span's. A cap is a wall-clock
    # decision; it should not also be a decision about which four days the
    # headline number describes. Deterministic given n and the file, so
    # --resume-from and --from-completions still line up.
    if a.n and len(events) > a.n:
        events = events[::len(events) // a.n][:a.n]
    oracle = None
    if a.oracle_direction:
        # LOUD, and on stderr as well, because a run whose prompts contain the
        # sign of the answer must never be mistaken later for a clean one. The
        # tag carries it too (pythia/slurm_eval_market.sh).
        n0 = len(events)
        events = [e for e in events if e["p_after"] != e["p_before"]]
        print("*" * 72)
        print("ORACLE DIRECTION IS ON. The prompt states which way the price "
              "moved,\nwhich is derived from p_after -- THE TARGET. This is a "
              "magnitude\ndiagnostic; no number from this run is a benchmark "
              "number.")
        print(f"dropped {n0 - len(events)} rows with an exactly flat move "
              f"(no direction to give); {len(events)} remain")
        print("*" * 72)
        print("FATAL-IF-UNNOTICED: oracle direction on", file=sys.stderr)
        oracle = ["up" if e["p_after"] > e["p_before"] else "down"
                  for e in events]
    prompts = [build_prompt(e, a.max_news, a.body_chars, a.arm,
                            variant=a.prompt_variant,
                            oracle_direction=(oracle[i] if oracle else None),
                            ask=a.ask)
               for i, e in enumerate(events)]
    target = [e["p_after"] for e in events]
    prior = [e["p_before"] for e in events]
    print(f"{len(events)} market-move examples, arm {a.arm}")
    if a.dry_run:
        print("\n--- first prompt ---\n" + prompts[0])
        print(f"\n--- target (price at t+h): {target[0]}  (prior {prior[0]})")
        return 0

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # ONLY WHEN SOMETHING READS IT. The HF model exists for the NATIVE
    # readout -- read_probabilities does a forward pass over it, guarded by
    # is_marker -- and for the hf generation backend. A baseline arm
    # generating under vLLM touches it nowhere: `model` reaches
    # _score_and_report and dies in the `if is_marker` branch it never
    # enters.
    #
    # Loading it anyway was not free. It put the weights on the card TWICE,
    # once here and once inside the engine, which is survivable for an 8B and
    # is not for a 59 GB gemma-4-31B-it on an 80 GB H100. And the label venv
    # has no `accelerate`, so `device_map="cuda"` raised outright there --
    # jobs 323863 and 323865, 57s and 26s, both after staging the model.
    #
    # The condition names the three readers rather than the one skipped case,
    # so a fourth reader added later fails loudly here instead of finding
    # None.
    need_hf_model = a.arm != "baseline" or a.backend == "hf"
    model = None
    if need_hf_model:
        # .to("cuda"), NOT device_map="cuda": device_map needs `accelerate`,
        # which the label venv (vllm 0.33, the only stack that loads
        # gemma-4 and Qwen3.8) does not carry -- every marker-arm eval there
        # died on it (jobs 324721, 324723). Loading to the CPU and moving is
        # the same placement for a single-device model.
        model = AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.bfloat16).eval()
        # ON THE CPU until the readout, when vLLM generates and nothing else
        # needs it: the engine is freed before scoring (`del llm` below), so
        # the two copies never share the card. Co-resident, a 27B needed
        # 54 GB of readout weights beside vLLM's share and fit no single
        # card (325729). The HF backend generates with it, so it moves now.
        if a.backend == "hf":
            model = model.to("cuda")
    else:
        print(f"no HF readout model: arm {a.arm} under --backend "
              f"{a.backend} reads only the text channel")

    is_marker = a.arm != "baseline"
    head = mid = None
    if is_marker:
        cands = ([pathlib.Path(a.model) / a.head_file] if a.head_file
                 else sorted(pathlib.Path(a.model).glob("prob_head*.pt")))
        cands = [c for c in cands if c.is_file()]
        if not cands:
            print(f"FATAL: no prob_head*.pt in {a.model}; a marker arm would "
                  "read no probability and score every row a format failure")
            return 1
        head, spec = load_head(cands[0])
        head = head.to("cuda", dtype=torch.float32)
        mid = marker_id(tok)
        # IS THE HEAD A SOLUTION OR A RUNAWAY. HEAD_MODE_REFIT re-solves the
        # readout by ridge regression every step with no gradient, and a
        # badly conditioned marker state makes the norm explode to fit the
        # targets -- with the reward still moving and the run completing. One
        # arm went 20.50 -> 46.65 -> 64.89 across its steps and was reported
        # as the project's best belief-RL result before anyone looked.
        norm = head_norm(head)
        print(f"head {spec.get('variant')} from {cands[0].name}, marker "
              f"{mid}" + (f", ||proj.w||={norm:.4f}" if norm else ""))
        if is_degenerate(norm) and not a.allow_diverged_head:
            print(f"FATAL: ||proj.weight|| = {norm:.4f} has diverged. Every "
                  "number below would describe a broken readout rather than "
                  "the arm. Run scripts/scan_head_norms.py and pick a step "
                  "whose norm is stable, or pass --allow-diverged-head.")
            return 1

    # CHAT TEMPLATE. The training parquet's `prompt` column holds message
    # lists -- [{"role": "user", "content": ...}] -- and VeRL applies the
    # template at rollout time, so every token the policy was trained on sat
    # inside <|im_start|>user ... <|im_start|>assistant. Tokenising the raw
    # string prompts the model OUT OF DISTRIBUTION, and job 294768's baseline
    # came back with 52.7% of rows unparseable.
    if not a.no_chat_template:
        # The event's date for templates with a "today" slot (Llama 3.1,
        # gpt-oss); ignored by the others. prob_token.chat_dates.
        from prob_token.chat_dates import today_of, user_message
        assert len(prompts) == len(events), "prompts and events out of step"
        prompts = [
            tok.apply_chat_template([user_message(q, today_of(e))],
                                    tokenize=False, add_generation_prompt=True)
            for q, e in zip(prompts, events)
        ]

    if a.from_completions:
        saved = json.loads(pathlib.Path(a.from_completions).read_text())
        by_id = {r["event_id"]: r for r in saved["rows"]}
        missing = [e.get("event_id", e.get("market_id")) for e in events
                   if e.get("event_id", e.get("market_id")) not in by_id]
        if missing:
            print(f"FATAL: {len(missing)} events absent from "
                  f"{a.from_completions}, e.g. {missing[:3]}")
            return 1
        if saved.get("arm") != a.arm:
            print(f"FATAL: saved generation is arm {saved.get('arm')!r}, "
                  f"not {a.arm!r}; the prompts differ by one span")
            return 1
        completions = [by_id[e.get("event_id", e.get("market_id"))]["completion"]
                       for e in events]
        truncated = int(saved.get("n_truncated", 0))
        print(f"re-scoring {len(completions)} saved completions "
              f"(cap {saved.get('max_new_tokens')}, "
              f"chat_template={saved.get('chat_template')})")
        return _score_and_report(a, events, prompts, completions, truncated,
                                 target, prior, tok, model, is_marker, head,
                                 mid)

    # ── generation, with progress and a recoverable partial ─────────────────
    #
    # This loop printed NOTHING and saved nothing until it finished. Jobs
    # 297366/297367 ran 4h20 of an 5h limit with a slurm log last written at
    # startup, so there was no way to tell a healthy run from a stalled one,
    # and a wall-clock kill would have discarded every completion -- on
    # node-local scratch, which pam_slurm_adopt makes unreachable the moment
    # the job ends.
    #
    # Both halves matter. The progress line makes the ETA checkable against
    # the time limit while the allocation is still alive; the checkpoint makes
    # a kill cost the remaining rows instead of all of them, because the
    # sidecar it writes is the same file --resume-from reads.
    done_by_id: dict = {}
    if a.resume_from:
        prior_run = json.loads(pathlib.Path(a.resume_from).read_text())
        if prior_run.get("arm") != a.arm:
            print(f"FATAL: {a.resume_from} is arm {prior_run.get('arm')!r}, "
                  f"not {a.arm!r}; the prompts differ by one span and the "
                  "reused completions would answer a different question")
            return 1
        if int(prior_run.get("max_new_tokens", a.max_new_tokens)) != \
                a.max_new_tokens:
            print(f"FATAL: {a.resume_from} was generated at "
                  f"{prior_run.get('max_new_tokens')} tokens, now "
                  f"{a.max_new_tokens}; mixing caps would make the truncation "
                  "rate a property of when a row happened to be generated")
            return 1
        done_by_id = {r["event_id"]: r for r in prior_run.get("rows", [])
                      if r.get("completion")}
        print(f"resuming: {len(done_by_id)} completions reused from "
              f"{a.resume_from}")

    raw_path = a.out.with_suffix(".completions.json")
    ids = [e.get("event_id", e.get("market_id")) for e in events]

    def checkpoint(done_n: int) -> None:
        """Write the sidecar --resume-from reads, atomically.

        tmp-then-rename, because a kill DURING the write would otherwise
        leave a truncated JSON file that reads as "no completions" -- worse
        than no checkpoint, since it looks like a valid empty one.
        """
        tmp = raw_path.with_suffix(".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({
            "arm": a.arm, "model": a.model, "partial": done_n < len(prompts),
            "n_done": done_n, "n_total": len(prompts),
            "n_truncated": truncated, "max_new_tokens": a.max_new_tokens,
            "chat_template": not a.no_chat_template,
            "rows": [{"event_id": ids[i], "completion": completions[i]}
                     for i in range(done_n)],
        }))
        tmp.replace(raw_path)

    # ── generate with vLLM when asked, which is 20-30x faster ─────────────
    #
    # The HF loop below took 17h20m for 1,711 single completions on one H200.
    # That is not the model's speed, it is `model.generate` with batch_size=8,
    # left padding and max_new_tokens=8192: no paged attention, no continuous
    # batching, and every batch of eight runs until its LONGEST member stops.
    # The judge does 2,400 prompts through vLLM in eight minutes on the same
    # hardware.
    #
    # THE HEAD DOES NOT NEED TO BE IN THE ENGINE. The readout is already a
    # separate forward pass over (prompt + completion) -- read_probabilities
    # below -- which is the same decoupling VeRL uses, where the probability
    # is read during the log-prob recompute rather than in the rollout.
    # vllm_worker.ProbHeadWorker exists for the case where the probability
    # must be SAMPLED as an action inside the rollout, and its sink records
    # one entry per decode step with no request identity, so pairing it to
    # prompts under continuous batching would be the packed-gather bug again.
    # Two passes avoid all of that.
    if a.backend == "vllm":
        from vllm import LLM, SamplingParams

        print(f"generating {len(prompts)} completions with vLLM "
              f"(cap {a.max_new_tokens})", flush=True)
        llm = LLM(model=a.model, max_model_len=a.max_model_len,
                  gpu_memory_utilization=a.gpu_frac,
                  tensor_parallel_size=1, trust_remote_code=True)
        # SELF-CONSISTENCY NEEDS TEMPERATURE. At temperature 0 all K
        # completions are the same string, so the mean of K is the single
        # sample and the run costs K times as much to measure nothing. This
        # is a FATAL rather than a silent bump of the temperature, because
        # the temperature is part of the condition every other number in
        # notes/ was measured under.
        if a.samples > 1 and a.temperature <= 0:
            print("FATAL: --samples > 1 needs --temperature > 0; at "
                  "temperature 0 every sample is the same string.",
                  file=sys.stderr)
            return 1
        force = a.force_marker and is_marker
        # gpt-oss writes its channels as special tokens; vLLM's default
        # detokenisation drops them, and then the forced suffix cannot tell
        # analysis from final and the readout re-tokenises a sequence the
        # head was never fit on. Kept for harmony only (as the chain sampler).
        harmony = "<|channel|>" in tok.get_vocab()
        sp = SamplingParams(n=a.samples, temperature=a.temperature,
                            top_p=1.0 if a.temperature == 0 else 0.95,
                            max_tokens=a.max_new_tokens - (16 if force else 0),
                            skip_special_tokens=not harmony,
                            **({"stop": [ANSWER_TAG], "include_stop_str_in_output": True}
                               if force and not (stop_after_think() and answer_style(tok) == "think")
                               else {}),
                            **(marker_ban_params(mid) if is_marker and ban_marker() else {}))
        # FAIL ON ONE PROMPT, NOT ON TWO THOUSAND. The post-generation guard
        # is correct and was far too late: it cost 41 minutes of H200 to learn
        # that a flag was missing. One prompt answers the same question.
        t_gen = time.time()
        outs = llm.generate(prompts, sp)
        # outputs[0] AND ONLY outputs[0] feeds `completions`, so every
        # existing number -- the headline Brier, the reasoning stats, the
        # saved completion text -- is byte-identical to a --samples 1 run at
        # the same temperature and seed. The other K-1 samples are parsed
        # into p_samples below and touch nothing else.
        completions = [o.outputs[0].text for o in outs]
        if is_marker and ban_marker():
            hit = sum(1 for o in outs if mid in o.outputs[0].token_ids)
            if hit:
                raise SystemExit(f"FATAL: PT_BAN_MARKER=1 but {hit} completions sampled <|prob|>")
        sample_probs = None
        if a.samples > 1:
            sample_probs = [[parse_text(s.text) for s in o.outputs]
                            for o in outs]
            got = [len([v for v in row if v is not None])
                   for row in sample_probs]
            print(f"  self-consistency: {a.samples} samples/event at "
                  f"temperature {a.temperature}; parsed "
                  f"{sum(got)}/{sum(len(r) for r in sample_probs)} "
                  f"({sum(1 for g in got if g == 0)} events parsed none)",
                  flush=True)
        truncated = sum(1 for o in outs
                        if o.outputs[0].finish_reason == "length")
        if force:
            completions = _force_all(a, completions, tok)
        print(f"  {len(completions)} rows in "
              f"{(time.time() - t_gen) / 60:.1f}m, {truncated} truncated",
              flush=True)
        checkpoint(len(completions))
        # Free the engine before the readout loads an HF copy of the same
        # weights; both at once does not fit.
        del llm
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        return _score_and_report(a, events, prompts, completions, truncated,
                                 target, prior, tok, model, is_marker, head,
                                 mid, sample_probs=sample_probs)

    if a.force_marker and is_marker:
        print("FATAL: --force-marker is implemented on the vllm path only",
              file=sys.stderr)
        return 1
    completions, truncated = [], 0
    t_gen = time.time()
    n_batches = (len(prompts) + a.batch_size - 1) // a.batch_size
    reused = 0
    for b, s in enumerate(range(0, len(prompts), a.batch_size)):
        chunk = prompts[s:s + a.batch_size]
        chunk_ids = ids[s:s + a.batch_size]
        if all(i in done_by_id for i in chunk_ids):
            for i in chunk_ids:
                completions.append(done_by_id[i]["completion"])
                reused += 1
        else:
            enc = tok(chunk, return_tensors="pt", padding=True,
                      add_special_tokens=not a.no_chat_template).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=a.temperature > 0,
                                     temperature=a.temperature or None,
                                     max_new_tokens=a.max_new_tokens,
                                     pad_token_id=tok.pad_token_id)
            new_tokens = gen[:, enc["input_ids"].shape[1]:]
            for i in range(len(chunk)):
                row = new_tokens[i]
                # TRUNCATION, counted separately from a format failure. "Ran
                # out of budget mid-reasoning" and "wrote something
                # unparseable" are different defects with different fixes, and
                # lumping them under fmtfail hides which one is happening.
                # Training allowed 8,192 response tokens; this eval defaulted
                # to 512.
                if int((row == tok.eos_token_id).sum()) == 0:
                    truncated += 1
                completions.append(tok.decode(row, skip_special_tokens=False))
        if (b + 1) % a.progress_every == 0 or b + 1 == n_batches:
            el = time.time() - t_gen
            rate = len(completions) / el if el > 0 else 0.0
            left = (len(prompts) - len(completions)) / rate if rate else 0.0
            print(f"  {len(completions)}/{len(prompts)} rows  "
                  f"{el / 60:.1f}m elapsed  ~{left / 60:.1f}m left  "
                  f"({truncated} truncated, {reused} reused)", flush=True)
        if a.checkpoint_every and (b + 1) % a.checkpoint_every == 0:
            checkpoint(len(completions))
    checkpoint(len(completions))
    if truncated:
        print(f"  WARNING: {truncated}/{len(prompts)} completions hit the "
              f"{a.max_new_tokens}-token cap without an EOS. Training allowed "
              f"8192 response tokens; a truncated row cannot carry its answer.")

    # Run metadata under a RESERVED key. The channel loop below iterates
    # summary.values() and calls .get("n") on each, so putting scalars at the
    # top level made it crash with
    #   AttributeError: 'int' object has no attribute 'get'
    # AFTER 35 minutes of generation had already completed (job 294772).
    # CHECKPOINT THE GENERATION FIRST. Everything above this line costs ~37
    # minutes of H200 time; everything below is arithmetic. Jobs 294771 and
    # 294772 both generated in full and then died in the report, losing 74
    # GPU-minutes to an AttributeError. The raw completions are written
    # before any of them is interpreted, so a bug in the scoring costs a
    # rerun of the scoring only.
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        raw = a.out.with_suffix(".completions.json")
        raw.write_text(json.dumps({
            "model": a.model, "arm": a.arm, "events": str(a.events),
            "max_new_tokens": a.max_new_tokens,
            "ask": a.ask, "prompt_variant": a.prompt_variant,
            "chat_template": not a.no_chat_template,
            "n_truncated": truncated,
            "rows": [{"event_id": e.get("event_id", e.get("market_id")),
                      "p_before": e["p_before"], "p_after": e["p_after"],
                      "completion": c}
                     for e, c in zip(events, completions)],
        }, indent=1))
        print(f"  raw completions -> {raw}")

    return _score_and_report(a, events, prompts, completions, truncated,
                             target, prior, tok, model, is_marker, head, mid)


if __name__ == "__main__":
    raise SystemExit(main())
