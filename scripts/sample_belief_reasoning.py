#!/usr/bin/env python3
"""Sample full-length reasoning on the belief-updating set, for stage-3 SFT.

WHY THIS EXISTS
---------------
The previous belief-updating SFT target was the whole response --
``<probability><|prob|>0.424</probability>`` -- so it did not shorten the
chain of thought, it removed it. Measured on the resulting checkpoint over
2,000 held-out events: ``think_rate 0.0``, median response 11 tokens. With
the marker at response index 1 its hidden state is a constant across a GRPO
group, every reward in the group is equal, and the advantage is identically
zero. See notes/rl_invalidated_no_reasoning.md.

So stage 3 has to be retrained on targets that CONTAIN a chain, and the
chain has to come from somewhere.

WHY SELF-SAMPLED, PER ARM
-------------------------
Each arm samples its OWN chains from its OWN stage-2 model. Sampling from a
different model would make the warm start chase a target the arm does not
produce -- the argument scripts/sample_warmstart.py already makes for the
binary task. So this script is run twice, once per arm, and the two SFT sets
are not interchangeable.

WHY THE MODEL'S OWN ANSWER, NOT p_after
---------------------------------------
Replacing the final span with the realised price makes the target internally
inconsistent: the chain argues its way to one number and the supervised span
says another. Because p_after is close to the prior on most events and far
from it on the few that matter, that inconsistency concentrates on exactly
the large moves -- so the lesson learned would be "ignore your own
reasoning", which is the pathology, not the fix.

Instead: sample ``--k`` chains, keep the one whose OWN answer is closest to
p_after, and write it unmodified. The target is always self-consistent, the
chain is always in-distribution for the arm, and best-of-k still pulls
toward the truth. ``head_target`` is that same chosen answer, for the same
reason -- a head supervised toward p_after while the text says something
else is the inconsistency again, one layer down.

Stage 3 is therefore a FORMAT AND CHANNEL warm start with a mild pull toward
the realised price. Accuracy is RL's job, and RL can finally do it, because
the marker now sits after thousands of sampled tokens.

THE MARKER ARM'S ANSWER IS NOT IN ITS TEXT, AND THIS SCRIPT USED TO LOOK FOR
IT THERE. Best-of-k needs each candidate's own answer. On the baseline that
is the decimal in the last span. On the marker arm the span holds the MARKER
and `scoring.parse_text` returns None for it by design -- "a bare marker
carries no digits: not text" -- so every well-formed marker candidate was
counted as "no readable candidate" and dropped. The k=1 n=100 smoke test
(jobs 309813/309814) wrote 100 of 100 baseline events and **3 of 100** marker
events, and the three survivors were the malformed ones that happened to leak
a decimal. Their head_target came from that leak: 0.6 against a p_after of
0.047.

So the marker arm's candidates are scored with
`scoring.parse_stated_probability`, which reads the number the chain argued
to in prose -- the same function the eval's `prose` channel uses, where it
beats the text channel on format failures (0.6% against 4.7% on job 314824).
It strips markers first because this model sprays them mid-prose, prefers an
explicit percentage over a bare decimal because the model moves between
scales inside one chain, and refuses anything ambiguous rather than guess,
since a wrong scale is a 100x error in the label. `force_marker_span` then
guarantees the WRITTEN target has a readable marker position, and its reason
is reported so the natural emission rate stays visible.

"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import re
import statistics as st
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from data.market_sft import (DECIMALS, MARKER_IN,  # noqa: E402
                             prior_of,
                             render_prompt, target_of)
from data.market_prompt import PROMPT_VARIANTS  # noqa: E402
from prob_token.infer_readout import force_marker_span  # noqa: E402
from prob_token.scoring import (parse_stated_probability,  # noqa: E402
                                parse_text, reasoning_stats)

MARKER_OUT = "<|prob|>"
# Anything of this shape in a TARGET is a token the model was never
# supervised to emit in a response. <|prob_in|> was found exactly this
# way -- by counting, after a 4,000-event run had already written it
# into 1,273 places -- so the count is printed on every run now.
_RESERVED_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>")


def load_events(path, limit, stride_for_coverage=True):
    rows = [json.loads(l) for l in pathlib.Path(path).read_text().splitlines()
            if l.strip()]
    if limit and len(rows) > limit:
        if stride_for_coverage:
            # STRIDED, not a prefix. The split is chronological, so the first
            # N events are the first few weeks -- the mistake that made a
            # 4-day window stand in for a 5-month validation set and moved
            # the do-nothing reference by 0.006.
            step = len(rows) // limit
            rows = rows[::step][:limit]
        else:
            rows = rows[:limit]
    return rows


def strip_stray_markers(text, marker=MARKER_OUT, keep_last=True):
    """Leave exactly one marker, the one in the answer span.

    With ``keep_last=False`` every marker goes, which is what the BASELINE
    arm needs: it has no marker span, so every occurrence is spray. It emits
    this token in 15.4% of its chains (614 of 4,000 on job 316635, 1,181
    markers, always in digit position -- "maybe 0.5<|prob|> or 0.58") because
    all arms share the extended tokenizer and the baseline never supervised
    that embedding. Writing those as targets would train the CONTROL arm to
    emit the marker, which is the one thing that distinguishes the arms.

    WHY THE TARGET MUST NOT CARRY THE SPRAY. The stage-2 marker model emits
    this token all over its prose on these prompts -- measured on the 316396
    canary as a MEDIAN OF 28 markers per chain, a maximum of 285, and every
    one of 100 chains affected. The readout survives it, because
    `anchor_positions` takes the LAST marker, but an SFT target does not: a
    target holding 28 markers teaches the model to emit 28 markers, and the
    next round's chains would be worse than this one's.

    This is a legitimate edit to the chain for the reason `force_marker_span`
    already gives: "The marker carries no information. It is a POINTER to the
    position whose hidden state holds the forecast." Removing pointers from
    prose does not change a word of what the chain argues. The one in the
    answer span is kept because that is the position the head reads.

    Returns ``(text, n_removed)``.
    """
    n = text.count(marker)
    if not n:
        return text, 0
    if not keep_last:
        return text.replace(marker, ""), n
    if n == 1:
        return text, 0
    head, tail = text.rsplit(marker, 1)
    return head.replace(marker, "") + marker + tail, n - 1


def arm_forces_a_marker(arm):
    """Whether this arm's target has a marker span to guarantee at all.

    The baseline does not: its answer is digits in the span, so there is
    nothing to force and no native-emission rate to report.
    """
    return arm != "baseline"


def clean_target(text, arm):
    """The text that gets WRITTEN as this arm's SFT target.

    Returns ``(text, n_removed, reason)``. The reason is
    `force_marker_span`'s word -- "native", "substituted" or "appended" --
    for the marker arm, so the natural emission rate stays reportable, and
    "baseline" for the arm that has no span to force.

    BOTH PROJECT MARKERS GO, and the input marker is the one that was
    missed: on job 316635's 4,000 baseline chains `<|prob_in|>` appeared
    1,273 times against `<|prob|>`'s 1,181. Neither belongs in a response --
    the baseline has no marker channel at all, and the input marker names a
    position in the PROMPT -- so for that arm every occurrence of either is
    spray. The marker arm keeps exactly one `<|prob|>`, the one in the
    answer span, because that is where its head reads.
    """
    if arm == "baseline":
        out, n = strip_stray_markers(text, MARKER_IN, keep_last=False)
        out, m = strip_stray_markers(out, MARKER_OUT, keep_last=False)
        return out, n + m, "baseline"
    # Forced FIRST, so a span holding the input marker is still counted as
    # "substituted" rather than vanishing into the strip below.
    out, why = force_marker_span(text, MARKER_OUT)
    out, n = strip_stray_markers(out, MARKER_IN, keep_last=False)
    out, m = strip_stray_markers(out, MARKER_OUT)
    return out, n + m, why


def candidate_answers(texts, arm):
    """Each candidate's own answer, read the way THAT ARM states one.

    The baseline writes digits in the span, so `parse_text` reads it. The
    marker arm writes `<|prob|>` there and `parse_text` returns None for it
    by design -- "a bare marker carries no digits: not text" -- so reading
    the marker arm this way counted every WELL-FORMED candidate as
    unreadable and dropped 97 of 100 on the first canary. Its number is in
    the prose instead, which is what `parse_stated_probability` reads.
    """
    if arm == "baseline":
        return [parse_text(t) for t in texts]
    return [parse_stated_probability(t) for t in texts]


def best_of_k(owner, answers, texts, targets):
    """Per event, the candidate whose OWN answer is closest to p_after.

    ``owner[j]`` is the event index of candidate ``j``; ``answers[j]`` is that
    candidate's own answer -- the decimal it wrote (baseline) or the value its
    head reads at the marker (prob_marker) -- and None where there is none.

    Returns ``(chosen, k1_err, n_cands)``: ``chosen[i] = (err, answer,
    text)`` for each event that had at least one readable candidate, the k=1
    error for each such event so the log can say what best-of-k bought, and
    how many readable candidates each event actually had.

    THE CHOSEN CHAIN IS WRITTEN UNMODIFIED and its own answer becomes
    head_target. Substituting p_after for either would make the target
    internally inconsistent -- the chain argues to one number and the
    supervision says another -- and because p_after is near the prior on most
    events and far from it on the few that matter, that inconsistency would
    land exactly on the large moves. The lesson learned would be "ignore your
    own reasoning", which is the pathology this stage exists to undo.
    """
    by_event = collections.defaultdict(list)
    first_seen = {}
    for j, i in enumerate(owner):
        if answers[j] is None:
            continue
        err = abs(answers[j] - targets[i])
        by_event[i].append((err, answers[j], texts[j]))
        # FIRST READABLE candidate per event, which is the k=1 reference.
        # Not "candidate 0": if that one is unreadable, k=1 would have
        # produced nothing for this event and comparing against it would
        # credit best-of-k with an event k=1 never had.
        first_seen.setdefault(i, err)
    chosen, k1_err, n_cands = {}, [], {}
    for i, cands in by_event.items():
        cands.sort(key=lambda t: t[0])
        chosen[i] = cands[0]
        n_cands[i] = len(cands)
        k1_err.append(first_seen[i])
    return chosen, k1_err, n_cands


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="the arm's stage-2 model")
    p.add_argument("--arm", required=True, choices=("baseline", "prob_marker"))
    # THE PROMPT THE CHAINS ARE SAMPLED UNDER, and it goes into the row, so
    # a stage-3 set built from them cannot be trained under one prompt and
    # scored under another without that being visible. "none" is what every
    # existing chain file was sampled with. "anchor" cuts the model's mean
    # update fourfold -- its targets are a different policy, which is the
    # point of sampling under it.
    p.add_argument("--prompt-variant", default="none",
                   choices=PROMPT_VARIANTS)
    p.add_argument("--events", required=True, help="the TRAIN split jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=4000)
    p.add_argument("--k", type=int, default=4,
                   help="chains per event; the best by |answer - p_after| wins")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="the RL ROLLOUT temperature, not the eval's 0.6: the "
                        "format is taught over the states RL will visit")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-frac", type=float, default=0.90)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-news", type=int, default=8)
    p.add_argument("--body-chars", type=int, default=2000)
    p.add_argument("--dump-raw",
                   help="write EVERY candidate here, kept or dropped, so a "
                        "drop can be inspected instead of reconstructed")
    a = p.parse_args(argv)

    events = load_events(a.events, a.limit)
    prompts = [render_prompt(e, a.arm, prior="text", max_news=a.max_news,
                             body_chars=a.body_chars,
                             variant=a.prompt_variant) for e in events]
    print(f"{len(events):,} events, arm={a.arm} k={a.k} "
          f"prompt={a.prompt_variant}", flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)

    # THINKING LEFT ON. Qwen3's template suppresses the chain only when
    # enable_thinking is explicitly False; passing nothing is what keeps it,
    # and the whole point of this script is to keep it.
    # The event's date for templates with a "today" slot (prob_token.chat_dates).
    from prob_token.chat_dates import today_of, user_message
    chat = [tok.apply_chat_template([user_message(q, today_of(e))],
                                    tokenize=False, add_generation_prompt=True)
            for q, e in zip(prompts, events)]

    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_frac,
              tensor_parallel_size=a.tp, trust_remote_code=True)
    # HARMONY (gpt-oss) writes its channels as SPECIAL tokens: <|channel|>
    # analysis<|message|>...<|end|><|start|>assistant<|channel|>final... .
    # vLLM's default detokenisation drops them, and the chain the SFT then
    # trains on is not the sequence the model generates. Kept for harmony
    # only, so the other bases' sampling is unchanged.
    harmony = "<|channel|>" in tok.get_vocab()
    sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=0.95,
                        max_tokens=a.max_new_tokens,
                        skip_special_tokens=not harmony)

    t0 = time.time()
    outs = llm.generate(chat, sp)
    gen_min = (time.time() - t0) / 60.0

    # ---- every candidate, flat, with the row it belongs to -------------
    # Flattened first because the marker arm scores through a forward pass
    # that wants one batch, not one event at a time.
    flat, owner, n_trunc = [], [], 0
    for i, o in enumerate(outs):
        for c in o.outputs:
            if c.finish_reason == "length":
                n_trunc += 1
            flat.append(c.text)
            owner.append(i)

    if a.dump_raw:
        # EVERY CANDIDATE, KEPT OR NOT. The smoke test dropped 97 of 100 and
        # saved none of them, so the reason had to be reconstructed from the
        # three survivors. A drop that cannot be inspected is a drop that
        # gets misdiagnosed.
        raw = pathlib.Path(a.dump_raw)
        raw.parent.mkdir(parents=True, exist_ok=True)
        with raw.open("w") as f:
            for i, t in zip(owner, flat):
                f.write(json.dumps({"event_id": events[i]["event_id"],
                                    "text": t}) + "\n")
        print(f"  raw candidates -> {raw}", flush=True)

    # ---- the written TARGET, and each candidate's own answer ------------
    n_forced = collections.Counter()
    n_stripped, n_sprayers = 0, 0
    texts = []
    for t in flat:
        fixed, removed, why = clean_target(t, a.arm)
        n_forced[why] += 1
        n_stripped += removed
        n_sprayers += 1 if removed else 0
        texts.append(fixed)
    if arm_forces_a_marker(a.arm):
        print(f"  marker span: {dict(n_forced)}", flush=True)
    # THE TWO ARMS READ THEIR ANSWER OUT OF DIFFERENT STRINGS. The
    # baseline's number IS its text, so it is read from the text that gets
    # written -- the value comes out the same either way, since parse_text
    # strips markers before float() exactly as clean_target does, so this is
    # a guard against a future parser that does not rather than a fix for a
    # disagreement that can happen today. The marker arm's number lives in the HEAD and its span
    # holds a pointer, so its answer is read from the RAW prose -- including
    # a decimal the model put in the span itself, which force_marker_span
    # substitutes away (78 of 200 candidates on the 316396 canary). That
    # decimal is the arm's stated belief and the best available head_target;
    # reading after the substitution would discard the clearest number the
    # chain produced.
    answers = candidate_answers(texts if a.arm == "baseline" else flat, a.arm)
    print(f"  stray markers stripped from the TARGET: {n_stripped:,} across "
          f"{n_sprayers:,} of {len(flat):,} candidates. The readout survives "
          f"the spray (it anchors on the last marker); a target carrying it "
          f"would teach it.", flush=True)
    # The answer-span marker is the one legitimate reserved token in a
    # target, so it is removed before counting. Whatever is left is a leak
    # nobody has looked at yet.
    unexpected = collections.Counter()
    for t in texts:
        bare, _ = strip_stray_markers(t, MARKER_OUT, keep_last=False)
        unexpected.update(_RESERVED_RE.findall(bare))
    left = dict(unexpected) if unexpected else "none beyond the answer marker"
    print(f"  reserved tokens left in the targets: {left}", flush=True)

    # ---- best-of-k per event -------------------------------------------
    targets = [target_of(e) for e in events]
    chosen, k1_err, n_cands = best_of_k(owner, answers, texts, targets)

    rows, kept_err = [], []
    n_unparsed = 0
    for i, (ev, prompt) in enumerate(zip(events, prompts)):
        if i not in chosen:
            n_unparsed += 1
            continue
        err, val, text = chosen[i]
        kept_err.append(err)
        row = {
            "event_id": ev["event_id"],
            "cluster_id": ev["cluster_id"],
            "prompt": prompt,
            "response": text,
            "arm": a.arm,
            "prior_channel": "text",
            "prompt_variant": a.prompt_variant,
            "p_before": prior_of(ev),
            "p_after": targets[i],
            # THE CHOSEN CHAIN'S OWN ANSWER. On the baseline that is the
            # decimal its span holds; on the marker arm the span holds the
            # marker and this is what the head reads there. Either way it is
            # the chain's own number, not p_after, so the chain and its
            # supervision cannot disagree.
            "head_target": round(val, DECIMALS),
            "n_candidates": n_cands[i],
        }
        rows.append(row)

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    stats = reasoning_stats([r["response"] for r in rows], tok)
    print(f"\nwrote {len(rows):,} of {len(events):,} events -> {out}")
    print(f"  generation {gen_min:.1f}m for {len(flat):,} chains "
          f"({len(flat) / max(gen_min * 60, 1e-9):.1f} chains/s)")
    print(f"  dropped: {n_unparsed:,} events with no readable candidate, "
          f"{n_trunc:,} of {len(flat):,} chains hit the token cap")
    # NOT for the baseline, whose only "reason" is "baseline": that arm has
    # no marker channel, so a native-emission rate of 0.0% reads as a
    # failure where it is the definition of the control. Job 317069 printed
    # "natively in 0 of 4,000 candidates (0.0%); the rest were forced:
    # {'baseline': 4000}", which is three false statements in one line.
    if arm_forces_a_marker(a.arm):
        nat = n_forced.get("native", 0)
        print(f"  marker emitted natively in {nat:,} of {len(flat):,} "
              f"candidates ({nat / max(len(flat), 1):.1%}); the rest were "
              f"forced: {dict(n_forced)}. Forcing changes the question from "
              f"'does it use its channel' to 'can the channel carry the "
              f"forecast' -- both are real and this is which one was asked.")
    print(f"  reasoning: {stats}")
    if stats.get("gradient_dead"):
        print("  FATAL: the marker still sits before "
              f"{reasoning_stats.__module__}.MIN_MARKER_POSITION; this data "
              "would reproduce the void sweep.", file=sys.stderr)
        return 1
    if kept_err:
        print(f"  |answer - p_after|: best-of-{a.k} "
              f"{st.mean(kept_err):.4f} (median {st.median(kept_err):.4f})")
    if k1_err:
        print(f"                       k=1        {st.mean(k1_err):.4f} "
              f"(median {st.median(k1_err):.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
