#!/usr/bin/env python3
"""Add the probability vocabulary to a released forecaster checkpoint.

Step 4 of the pipeline. Takes a post-trained checkpoint
(``nikhilchandak/OpenForecaster-8B`` or ``LlamaForecaster-8B``) and produces the
treatment arm's initialisation: the same weights, plus ``n_buckets`` grid tokens
and a marker, with both embedding matrices resized and the new rows initialised.

The control arm needs no surgery -- it trains from the released checkpoint
unchanged -- so only treatment arms are produced here.

Verification is the point of this script
----------------------------------------
Writing the checkpoint is three lines. The value is in refusing to write one
that would fail silently later, so every check below is fatal:

1. **Existing token ids are unchanged.** Brief section 4: the intervention must
   be strictly additive, because digits carry dates, IDs, versions and code.
2. **New tokens are atomic.** A probability spread over several positions has no
   single hidden state and no single action.
3. **New tokens survive ``skip_special_tokens=True``.** This is the one that
   would have destroyed the experiment: upstream decodes with that flag, so a
   *special* probability token is deleted before anything parses it, every
   response becomes a format failure, and H1 reads as refuted. See
   ``notes/experimental_log.md``, session 4.
4. **``config.vocab_size`` covers ``len(tokenizer)``.** VeRL's vLLM rollout
   masks logits above ``len(tokenizer)``; a mismatch makes the new tokens
   unemittable.
5. **New rows are distinct and finite.** Identical rows give identical logits
   and identical gradients, so the grid would be unlearnable by symmetry.
6. **The model still generates coherent text.** A smoke generation, because a
   broken resize can leave the model producing noise.

Usage
-----
::

    python scripts/prepare_arm_checkpoints.py \\
        --base-model /data/lab/prob_token/models/OpenForecaster-8B \\
        --out-dir /data/lab/prob_token/models \\
        --arms prob_marker
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from prob_token.tokenizer import (  # noqa: E402
    MARKER_SPEC,
    ProbTokenSpec,
    resize_model_embeddings,
)

#: Surface forms whose ids must not move. Checked, not assumed.
INVARIANT_FORMS = [
    "0", "1", "5", "9", ".", "%", "0.637", "2025", "2025-10-04", "v1.2.3",
    "<answer>", "</answer>", "<probability>", "</probability>",
    "<think>", "</think>", " the", "Hello",
]

PROBE = (
    "On 2025-10-04 version 0.63 shipped; turnout was 63.7% and the index "
    "closed at 4,192.55 (up 1.8%)."
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default="nikhilchandak/OpenForecaster-8B")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--arms", nargs="+", default=["prob_marker"],
                   metavar="ARM[:INIT_STRATEGY]",
                   help="prob_marker, optionally with a geometry: "
                        "prob_marker:fourier_codes. Validated below rather than "
                        "by `choices`, which cannot express the suffix.")
    p.add_argument("--n-buckets", type=int, default=1001)
    p.add_argument("--init-strategy", default="digits",
                   choices=["random", "probability_words", "digits", "mean",
                            "fourier_codes", "bittoken_codes",
                            "fixed_point_codes", "random_codes"],
                   help="default for arms that do not name one. An arm may "
                        "carry its own: --arms prob_marker:fourier_codes")
    p.add_argument("--init-std", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shared-marker", action="store_true",
                   help="one token for both directions, as brief section 6.1 "
                        "specifies; the default adds a separate <|prob_in|>")
    # fp32, deliberately. VeRL loads the ACTOR in fp32 unless model_dtype is
    # set (fsdp_workers.py:251-253) and upstream's 8B script does not set it, so
    # upstream trained fp32 master weights. from_pretrained then upcasts
    # whatever we store -- but upcasting cannot restore mantissa bits a bf16
    # save threw away. Measured on model.embed_tokens.weight: a bf16 round trip
    # leaves 25% of parameters off by more than 0.1%.
    #
    # Storing the treatment init at bf16 would therefore start the treatment arm
    # from rounded weights while the control started from the exact released
    # ones: an unmatched difference between a treatment and its control, and one
    # that handicaps the arm under test. fp32 costs 31 GB to stage instead of
    # 16; slurm_prestage.sh moves that off the GPUs, which is what it is for.
    p.add_argument("--dtype", default="float32")
    p.add_argument("--device", default="cpu",
                   help="cpu is fine and avoids holding a GPU for file I/O")
    p.add_argument("--skip-generation-check", action="store_true",
                   help="skip the smoke generation (much faster on CPU)")
    return p.parse_args(argv)


def split_arm(arm: str) -> tuple[str, str | None]:
    """``"prob_marker:fourier_codes"`` -> ``("prob_marker", "fourier_codes")``.

    Once an arm carries a geometry (decision D23) the init strategy is part of
    its IDENTITY, so it belongs in the checkpoint name. Writing every strategy
    to one directory would mean the last build silently wins and the arms would
    be indistinguishable on disk.
    """
    base, _, strategy = arm.partition(":")
    return base, (strategy or None)


def spec_for(arm: str, args) -> ProbTokenSpec:
    arm, strategy = split_arm(arm)
    init_strategy = strategy or args.init_strategy
    # --shared-marker reproduces brief section 6.1 exactly: ONE token serving
    # both directions, e(p) = e_PROB + P f(p). Two separate ids is the
    # variant, not the design, and both are worth running -- sharing lets the
    # model's learned sense of the marker transfer between reading a
    # probability in and writing one out, while separating them removes any
    # need to tell the roles apart by position.
    return ProbTokenSpec(
        # No seed_for_codes: it seeded only the retired *_codes strategies and
        # left ProbTokenSpec in ab98746 (2026-11-06), whose message says
        # "tests incomplete" -- this call was the casualty. Every surgery since
        # died here in TypeError before touching a weight; found when the
        # gemma-4 port ran the script for the first time in twelve days.
        scheme="marker", init_strategy=init_strategy, init_std=args.init_std,
        input_marker=None if args.shared_marker else "<|prob_in|>",
    )


def fatal(message: str) -> None:
    print(f"FATAL: {message}", file=sys.stderr)
    raise SystemExit(1)


def prepare(arm: str, args) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n{'=' * 64}\n  arm: {arm}\n{'=' * 64}")
    spec = spec_for(arm, args)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=getattr(torch, args.dtype)
    )
    model.to(args.device).eval()
    # THE TEXT CONFIG, not the top-level one. gemma-4 and Qwen3.8 are
    # ...ForConditionalGeneration wrappers whose config nests hidden_size and
    # vocab_size under text_config, so `tcfg.hidden_size` does not
    # exist there and the head would be sized from nothing
    # (slurm_check_verl_arch.sh). get_text_config() returns text_config for a
    # wrapper and the config itself for Qwen3, so one accessor serves both and
    # the Qwen3-8B surgery is unchanged.
    tcfg = model.config.get_text_config()

    rows_before = model.get_input_embeddings().weight.shape[0]
    tokens_before = len(tokenizer)
    tied = bool(getattr(tcfg, "tie_word_embeddings",
                        getattr(model.config, "tie_word_embeddings", False)))
    print(f"  base: vocab_rows={rows_before} len(tokenizer)={tokens_before} tied={tied}")

    before_ids = {f: tokenizer.encode(f, add_special_tokens=False) for f in INVARIANT_FORMS}
    before_probe = tokenizer.encode(PROBE, add_special_tokens=False)

    ids = resize_model_embeddings(
        model, tokenizer, spec, original_vocab_size=tokens_before, seed=args.seed
    )
    model.to(args.device)
    rows_after = model.get_input_embeddings().weight.shape[0]
    print(f"  added {len(ids)} tokens; rows {rows_before} -> {rows_after}; "
          f"len(tokenizer) {tokens_before} -> {len(tokenizer)}")

    # --- check 1: existing ids unchanged -------------------------------------
    after_ids = {f: tokenizer.encode(f, add_special_tokens=False) for f in INVARIANT_FORMS}
    moved = [f for f in INVARIANT_FORMS if before_ids[f] != after_ids[f]]
    if moved:
        fatal(f"token ids changed for {moved}; the intervention must be additive")
    if before_probe != tokenizer.encode(PROBE, add_special_tokens=False):
        fatal("mixed numeric text tokenizes differently after surgery")
    print(f"  [ok] {len(INVARIANT_FORMS)} invariant forms unchanged; probe unchanged")

    # --- check 2: atomic -----------------------------------------------------
    sample = list(ids)[:: max(1, len(ids) // 8)]
    for token in sample:
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if encoded != [ids[token]]:
            fatal(f"{token!r} is not atomic: {encoded}")
    print(f"  [ok] {len(sample)} sampled tokens are atomic")

    # --- check 3: survive skip_special_tokens --------------------------------
    # The marker must survive skip_special_tokens, which upstream decodes with.
    # If it were stripped, the <probability> span would arrive empty, every
    # response would be a format failure, and the architecture would read as
    # refuted. There is no value to round-trip here -- the marker carries none,
    # the head supplies it -- so presence is the whole check.
    text = f"<answer>Yes</answer>\n<probability>{spec.marker}</probability>"
    decoded = tokenizer.decode(
        tokenizer.encode(text, add_special_tokens=False), skip_special_tokens=True
    )
    if spec.marker not in decoded:
        fatal(
            f"{spec.marker} is stripped by skip_special_tokens=True. Upstream "
            "decodes with that flag, so every response would be a format "
            "failure. The token must be added with special_tokens=False."
        )
    print(f"  [ok] {spec.marker} survives skip_special_tokens")

    # --- check 4: config consistency -----------------------------------------
    if tcfg.vocab_size < len(tokenizer):
        fatal(
            f"config.vocab_size {tcfg.vocab_size} < len(tokenizer) "
            f"{len(tokenizer)}; vLLM masks logits above len(tokenizer)"
        )
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is not None and output_embeddings.weight.shape[0] < len(tokenizer):
        fatal("LM head is smaller than the tokenizer; new tokens are unemittable")
    print(f"  [ok] config.vocab_size={tcfg.vocab_size} >= len(tokenizer)")

    # --- check 5: new rows distinct and finite -------------------------------
    index = torch.tensor(sorted(ids.values()))
    new_rows = model.get_input_embeddings().weight.data[index].float()
    if not torch.isfinite(new_rows).all():
        fatal("new embedding rows contain non-finite values")
    n_unique = torch.unique(new_rows, dim=0).shape[0]
    if n_unique != new_rows.shape[0]:
        fatal(
            f"only {n_unique}/{new_rows.shape[0]} new rows are distinct; identical "
            "rows make the grid unlearnable by symmetry"
        )
    existing = model.get_input_embeddings().weight.data[:tokens_before].float()
    print(f"  [ok] {n_unique} distinct new rows; "
          f"norm {new_rows.norm(dim=-1).mean():.4f} vs existing {existing.norm(dim=-1).mean():.4f}")

    # --- check 6: still generates --------------------------------------------
    if not args.skip_generation_check:
        encoded = tokenizer(
            "Question: Will the treaty be signed by March?\nAnswer:",
            return_tensors="pt",
        ).to(args.device)
        with torch.no_grad():
            generated = model.generate(
                **encoded, max_new_tokens=16, do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        continuation = tokenizer.decode(
            generated[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True
        )
        if not continuation.strip():
            fatal("model generated nothing after surgery")
        print(f"  [ok] generates: {continuation[:60]!r}")

    # --- the marker arm's readout head ---------------------------------------
    # The marker arm's value lives on the hidden state at the <|prob|>
    # position, so a head has to exist before anything can read a probability
    # out of the model.
    #
    # A SCALAR SIGMOID, not a categorical over the grid. This used to be a
    # 1001-way BucketHead for a reason that no longer holds: a deterministic
    # scalar has no log-pi term, so GRPO gives it exactly zero gradient and it
    # would hold its initialisation for the whole run
    # (notes/decisions.md D16). head_mode=refit answers that directly -- it
    # re-solves the readout by ridge regression every step BECAUSE the scalar
    # gets no gradient -- so the categorical head is no longer the fix for
    # anything.
    #
    # It was also actively in the way. The tie encodes the prior as the output
    # head's minimum-norm preimage, z = (logit(p) - b) * w / ||w||^2, which
    # needs w to be ONE vector; with a bucket head the tied arm could not
    # start at all (job 299651, size mismatch [1001, 4096] against [1, 4096]).
    head_info = None
    if spec.scheme == "marker":
        from prob_token.heads import ScalarSigmoidHead

        head = ScalarSigmoidHead(int(tcfg.hidden_size), prenorm=True)
        # w MUST NOT BE ZERO, and ScalarSigmoidHead zero-initialises it so
        # that p starts at exactly 0.5. That is right for a readout and fatal
        # for the TIED INPUT arm: the tie encodes the prior as
        # z = (logit(p) - b) * w / ||w||^2, tied_input guards ||w||^2 == 0 by
        # injecting exact zeros rather than NaN -- so the arm would inject
        # NOTHING and be the no-prior condition under the tied arm's name,
        # for the whole SFT, because the LM loss never touches the head.
        #
        # The bucket head this replaces had a non-zero w only by accident of
        # Linear's default init. Made deliberate here.
        #
        # std 0.008 because the injected vector's norm goes as 1/||w||:
        # it gives ||w|| ~ 0.52 and an injection of ~1.37, the same order as
        # the marker's own embedding (1.577). Larger w makes the payload too
        # quiet to read, smaller makes it too loud to address.
        torch.manual_seed(0)
        with torch.no_grad():
            torch.nn.init.normal_(head.proj.weight, std=8e-3)
        # Initialised at p=0.5 and NOT CONSTANT. An edge-valued init is the
        # main cause of the collapse failure mode in brief section 21; a
        # constant one is the other way to be useless, and a scalar head has
        # no entropy to check so the spread is what says it is alive.
        with torch.no_grad():
            probe = torch.randn(64, int(tcfg.hidden_size)) * 96.0
            out = head(probe)
            mean_p = float(out.probability.mean())
            sd_p = float(out.probability.std())
        if abs(mean_p - 0.5) > 0.05:
            fatal(f"head initialises to mean p={mean_p:.4f}, not 0.5")
        w_norm = float(head.proj.weight.norm())
        if w_norm <= 0.0:
            fatal(
                "head has ||w|| = 0, so the tied input arm would inject "
                "exact zeros and silently be the no-prior condition"
            )
        if sd_p < 1e-6:
            fatal(
                f"head initialises constant (sd {sd_p:.2e}): its output does "
                "not depend on the hidden state, so the readout is dead "
                "before training"
            )
        print(f"  [ok] head: scalar_sigmoid, mean p={mean_p:.4f}, "
              f"sd {sd_p:.4f}, ||w||={w_norm:.4f}")

        n_head_params = sum(t.numel() for t in head.state_dict().values())
        head_info = {
            "type": "scalar_sigmoid",
            "hidden_size": int(tcfg.hidden_size),
            "prenorm": True,
            "parameters": n_head_params,
            "init_mean_probability": mean_p,
            "init_sd_probability": sd_p,
            "init_w_norm": w_norm,
            "path": "prob_head.pt",
        }

    # --- save ----------------------------------------------------------------
    base_arm, strategy = split_arm(arm)
    suffix = base_arm if strategy is None else f"{base_arm}_{strategy}"
    out = Path(args.out_dir) / f"{Path(args.base_model).name}-{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    copy_processor_files(Path(args.base_model), out)

    # --- check 7: what landed ON DISK ----------------------------------------
    # Checks 1-6 read the in-memory model. vLLM and VeRL read config.json, and
    # for a wrapper the number that sizes the LM head is text_config.vocab_size
    # -- so a surgery could pass every check above and still write a config
    # that masks the new token. gemma-4's vocab is 262,144 with NO padding, so
    # here the marker forces a real resize instead of landing in spare rows.
    on_disk = json.loads((out / "config.json").read_text())
    disk_vocab = (on_disk.get("text_config") or {}).get("vocab_size") \
        or on_disk.get("vocab_size")
    if disk_vocab is None or int(disk_vocab) < len(tokenizer):
        fatal(f"saved config.json vocab_size {disk_vocab} < len(tokenizer) "
              f"{len(tokenizer)}; vLLM would mask the new token")
    disk_hidden = (on_disk.get("text_config") or {}).get("hidden_size") \
        or on_disk.get("hidden_size")
    if int(disk_hidden) != int(tcfg.hidden_size):
        fatal(f"saved hidden_size {disk_hidden} != the {tcfg.hidden_size} the "
              "head was built for")
    print(f"  [ok] on disk: vocab_size {disk_vocab} >= len(tokenizer) "
          f"{len(tokenizer)}; hidden_size {disk_hidden}")
    if head_info is not None:
        # vllm_worker._load_head reads this path via PROB_HEAD_PATH.
        # The SPEC travels with the weights. load_head rebuilds the head from
        # spec["variant"] and spec["hidden_size"], so a file carrying only the
        # state_dict raises KeyError("spec") at load time -- which is how the
        # eval gate died on both marker arms after a successful SFT.
        torch.save({
            "head": head.state_dict(),
            "spec": {
                "variant": "scalar_sigmoid",
                "hidden_size": int(tcfg.hidden_size),
            },
        }, out / head_info["path"])
        print(f"  saved head ({head_info['parameters'] / 1e6:.1f}M params) -> "
              f"{out / head_info['path']}")
    print(f"  saved -> {out}")

    metadata = {
        "arm": arm,
        "base_model": args.base_model,
        "scheme": spec.scheme,
        # Always null now. The key is kept so a reader comparing this file
        # against a checkpoint prepared before the bucket scheme was retired
        # sees the same shape, with the difference stated rather than missing.
        "n_buckets": None,
        "marker": spec.marker,
        "init_strategy": spec.init_strategy,
        "init_std": spec.init_std,
        "seed": args.seed,
        "dtype": args.dtype,
        "tie_word_embeddings": tied,
        "tokens_added": len(ids),
        "len_tokenizer_before": tokens_before,
        "len_tokenizer_after": len(tokenizer),
        "embedding_rows_before": rows_before,
        "embedding_rows_after": rows_after,
        "config_vocab_size": int(tcfg.vocab_size),
        "new_token_id_min": int(index.min()),
        "new_token_id_max": int(index.max()),
        "added_as_special_tokens": False,
        # Embedding rows AND the head. The marker arm adds no rows at all --
        # Qwen3's padded embedding absorbs the single token -- so counting only
        # rows reported it as "+0.0M params" while it was carrying a 4.1M-
        # parameter readout. Table 1 would have been wrong.
        "embedding_param_delta": int(
            (rows_after - rows_before) * tcfg.hidden_size * (1 if tied else 2)
        ),
        "head_param_delta": 0 if head_info is None else int(head_info["parameters"]),
        "trainable_param_delta": int(
            (rows_after - rows_before) * tcfg.hidden_size * (1 if tied else 2)
            + (0 if head_info is None else head_info["parameters"])
        ),
        "head": head_info,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "prob_token_metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


VALID_ARMS = ("prob_marker",)
#: The *_codes strategies are retired with the bucket scheme (ProbTokenSpec
#: explains why); offering them here only defers the refusal to a TypeError.
VALID_STRATEGIES = ("random", "probability_words", "digits", "mean")


#: Processor configs vLLM reads for a multimodal ARCHITECTURE even when the
#: inputs are text only. tokenizer.save_pretrained does not write them, so a
#: surgery output without them cannot be served: gemma-4's marker evals died
#: with "Can't load feature extractor" (325513) while its baseline, whose
#: directory came from VeRL's own save of the base model, loaded fine.
PROCESSOR_FILES = ("processor_config.json", "preprocessor_config.json",
                   "video_preprocessor_config.json")


def copy_processor_files(src: Path, dst: Path) -> list[str]:
    import shutil
    copied = []
    for name in PROCESSOR_FILES:
        f = Path(src) / name
        if f.is_file() and not (Path(dst) / name).exists():
            shutil.copy2(f, Path(dst) / name)
            copied.append(name)
    return copied


def main(argv=None) -> int:
    args = parse_args(argv)
    for arm in args.arms:
        base, strategy = split_arm(arm)
        if base not in VALID_ARMS:
            fatal(f"unknown arm {base!r}; known: {VALID_ARMS}")
        if strategy is not None and strategy not in VALID_STRATEGIES:
            fatal(f"unknown init strategy {strategy!r}; known: {VALID_STRATEGIES}")
    results = [prepare(arm, args) for arm in args.arms]
    print(f"\n{'=' * 64}")
    for metadata in results:
        print(f"  {metadata['arm']}: +{metadata['tokens_added']} tokens, "
              f"+{metadata['embedding_param_delta'] / 1e6:.1f}M embedding "
              f"+ {metadata['head_param_delta'] / 1e6:.1f}M head "
              f"= +{metadata['trainable_param_delta'] / 1e6:.1f}M params")
    print(
        "\nThe control arm trains from the released checkpoint unchanged; only\n"
        "treatment arms are produced here. Next: the warm-start SFT pass."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
