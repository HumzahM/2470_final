"""SFT examples whose token sequence is exactly what inference produces.

VeRL 0.9.1's MultiTurnSFTDataset renders each chat turn separately and
concatenates, and on the three models this project trains that is not the
sequence the model sees when it generates. Measured 2026-11-18 with the real
tokenizers and the real dataset class:

  Qwen3-8B, Qwen3.8-27B  The whole-conversation render inserts an empty
      ``<think>\\n\\n</think>`` before the last assistant turn, so the per-turn
      concatenation differs and the dataset REFUSES (its own assertion). The
      escape hatch, ignore_input_ids_mismatch, trains on a third sequence
      that is neither.
  gemma-4-26B-A4B-it     The generation prompt ends
      ``<|turn>model\\n<|channel>thought\\n<channel|>`` -- an empty thought
      channel the template pre-fills at inference -- but the rendered
      assistant turn omits it. VeRL masks by the generation prompt's LENGTH,
      so the mask overran four tokens into the response: "The article says
      Musk" was never trained on, and the model would be trained without the
      channel prefix it always sees when generating.

The rule here is one line and model-agnostic::

    input  = apply_chat_template([user], add_generation_prompt=True)
           + the text the model generated after that prompt
           + the template's end-of-turn token
    loss   = on the generated text and the end-of-turn token only

The SFT targets are chains sampled by scripts/sample_belief_reasoning.py,
which stores exactly the text generated after that same generation prompt,
so the trained sequence is the inference sequence by construction -- the
gemma thought channel, the Qwen think block, all of it.

Plugged in through VeRL's ``data.custom_cls`` (path to this file, name
``InferenceAlignedSFTDataset``); the constructor and the per-item dict match
MultiTurnSFTDataset's no-padding contract.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

#: Rendered as the assistant's content to find what the template appends
#: after a turn. Any string the template does not rewrite would do.
_SENTINEL = "PT_END_OF_TURN_PROBE_7f3a"


def inference_prompt(tokenizer, prompt: str, today: str | None = None,
                     **chat_kwargs) -> str:
    """The prompt exactly as the eval and the rollout render it.

    ``today`` is the event's ISO date, read by templates that carry one
    (prob_token.chat_dates); others ignore it.
    """
    from prob_token.chat_dates import user_message
    return tokenizer.apply_chat_template(
        [user_message(prompt, today)], tokenize=False,
        add_generation_prompt=True, **chat_kwargs)


def end_of_turn(tokenizer, **chat_kwargs) -> str:
    """The token that closes an assistant turn, read off the template.

    REFUSED unless it is ONE token the model is configured to stop on: a
    response trained to end in something generation does not stop at would
    teach the model to run on past its answer.
    """
    full = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"},
         {"role": "assistant", "content": _SENTINEL}], tokenize=False,
        **chat_kwargs)
    i = full.rfind(_SENTINEL)
    if i < 0:
        raise ValueError("the chat template rewrote the assistant content; "
                         "cannot locate its end-of-turn")
    end = full[i + len(_SENTINEL):].rstrip()
    ids = tokenizer(end, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise ValueError(f"end-of-turn {end!r} is {len(ids)} tokens, not one")
    stops = set()
    for src in (getattr(tokenizer, "eos_token_id", None),
                getattr(getattr(tokenizer, "generation_config", None),
                        "eos_token_id", None)):
        if isinstance(src, int):
            stops.add(src)
        elif src:
            stops.update(src)
    # the generation_config lives beside the tokenizer on disk; a tokenizer
    # object does not always carry it, so the template's own turn closer is
    # also accepted when it is a registered special token
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    if ids[0] not in stops and ids[0] not in special:
        raise ValueError(f"end-of-turn {end!r} (id {ids[0]}) is neither an eos "
                         "id nor a special token; generation would not stop")
    return end


#: Where the answer span begins; ``answer_only`` trains from here on.
ANSWER_OPEN = "<probability>"

#: The marker whose state the SFT head loss reads (verl09_marker.MARKER).
MARKER = "<|prob|>"


def head_target_row(ids, mask, marker_id: int, p: float):
    """Per-token target for the SFT head loss: ``1 + p`` AT the marker token
    (the last one in the trained span), 0 elsewhere -- pt_rl_signals.
    encode_target's encoding over the whole sequence. The loss rolls it left
    by one, exactly as VeRL's sft_loss rolls loss_mask, so it lands on the
    state that PREDICTS the marker: the state the rollout's head reads."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"head target {p} is not a probability")
    js = [i for i, (t, m) in enumerate(zip(ids, mask)) if t == marker_id and m]
    if not js:
        raise ValueError("head target: no trained <|prob|> token in the example")
    row = torch.zeros(len(ids), dtype=torch.float32)
    row[js[-1]] = 1.0 + float(p)
    return row


def _sidecar(parquet_files) -> list:
    """The build's jsonl beside each parquet (same stem, same row order)."""
    import json
    import pathlib
    rows = []
    for f in parquet_files:
        j = pathlib.Path(f).with_suffix(".jsonl")
        if not j.is_file():
            raise FileNotFoundError(f"head target: no {j.name} beside {f}")
        rows += [json.loads(line) for line in j.open() if line.strip()]
    return rows


ANSWER_CLOSE = "</probability>"


def encode(tokenizer, prompt: str, response: str, *, end: str | None = None,
           answer_only: bool = False, marker_only: bool = False,
           today: str | None = None, **chat_kwargs):
    """``(input_ids, loss_mask)`` lists for one example. Pure, so testable.

    ``answer_only`` puts the loss on the answer span and the end of turn ONLY
    -- every token overlapping the last ``<probability>`` onward -- and none
    on the reasoning. The reasoning stays the model's own, as context: the
    "minimal SFT" that teaches the marker arm to EMIT ``<|prob|>`` without
    teaching it to reason differently from the untrained model. The token
    ids are the same either way; only the mask changes.

    ``marker_only`` is narrower still: the loss is on the tokens covering
    ``<|prob|></probability>`` and nothing else -- not ``<probability>``, not
    the end of turn. The prompt already asks for the answer span and the
    untrained models write it, so the one thing left to teach is to put the
    marker where the digits would go. The whole chain stays in the sequence
    as context, so rollouts still reason and the state the head reads still
    depends on sampled tokens (unlike the 13-token SFT of
    rl_invalidated_no_reasoning, whose targets had no reasoning at all).
    """
    if answer_only and marker_only:
        raise ValueError("answer_only and marker_only are exclusive")
    end = end_of_turn(tokenizer, **chat_kwargs) if end is None else end
    p_ids = tokenizer(inference_prompt(tokenizer, prompt, today, **chat_kwargs),
                      add_special_tokens=False)["input_ids"]
    if marker_only:
        lo = response.rfind(MARKER)
        hi = response.rfind(ANSWER_CLOSE)
        if lo < 0 or hi < lo:
            raise ValueError("marker_only: the response has no <|prob|></probability>")
        hi += len(ANSWER_CLOSE)
        enc = tokenizer(response + end, add_special_tokens=False,
                        return_offsets_mapping=True)
        r_ids = enc["input_ids"]
        # Every token OVERLAPPING [lo, hi): a token straddling a seam is
        # trained rather than dropped, as answer_only does at its cut.
        r_mask = [1 if (e > lo and s_ < hi) else 0 for (s_, e) in enc["offset_mapping"]]
        if not any(r_mask):
            raise ValueError("marker_only: no token covers <|prob|></probability>")
        return p_ids + r_ids, [0] * len(p_ids) + r_mask
    if not answer_only:
        r_ids = tokenizer(response + end, add_special_tokens=False)["input_ids"]
        return p_ids + r_ids, [0] * len(p_ids) + [1] * len(r_ids)
    cut = response.rfind(ANSWER_OPEN)
    if cut < 0:
        raise ValueError("answer_only: the response has no answer span")
    enc = tokenizer(response + end, add_special_tokens=False,
                    return_offsets_mapping=True)
    r_ids = enc["input_ids"]
    # A token whose span ENDS past the cut overlaps the answer: include it,
    # so a token straddling the seam (e.g. "\n<") is trained, not dropped.
    r_mask = [1 if e > cut else 0 for (_s, e) in enc["offset_mapping"]]
    if not any(r_mask):
        raise ValueError("answer_only: no token covers the answer span")
    return p_ids + r_ids, [0] * len(p_ids) + r_mask


class InferenceAlignedSFTDataset(Dataset):
    """Drop-in for MultiTurnSFTDataset, no-padding mode, prompt/response
    columns. See the module docstring for why it exists."""

    def __init__(self, parquet_files, tokenizer, config, processor=None,
                 max_samples: int = -1):
        import pandas as pd
        config = config or {}
        if config.get("pad_mode", "no_padding") != "no_padding":
            raise ValueError("InferenceAlignedSFTDataset supports pad_mode="
                             "no_padding only")
        self.tokenizer = tokenizer
        self.max_length = int(config.get("max_length", 16384))
        self.truncation = config.get("truncation", "error")
        if self.truncation != "error":
            # Truncating a chain silently cuts off its answer, which is the
            # one part the SFT exists to teach. Refuse rather than train on it.
            raise ValueError("truncation must be 'error': a truncated chain "
                             "loses its answer span")
        self.prompt_key = config.get("prompt_key", "prompt")
        self.response_key = config.get("response_key", "response")
        self.chat_kwargs = dict(config.get("apply_chat_template_kwargs") or {})
        if not isinstance(parquet_files, (list, tuple)):
            parquet_files = list(parquet_files) if not isinstance(
                parquet_files, str) else [parquet_files]
        df = pd.concat([pd.read_parquet(p) for p in parquet_files],
                       ignore_index=True)
        if max_samples and max_samples > 0:
            df = df.iloc[:max_samples]
        self.prompts = df[self.prompt_key].tolist()
        self.responses = df[self.response_key].tolist()
        # The event's date, for templates with a "today" slot (chat_dates).
        self.todays = (df["today"].tolist() if "today" in df.columns
                       else [None] * len(df))
        # A DATED TEMPLATE WITH NO DATE renders its stock one (Llama: 26 Jul
        # 2024, cutoff December 2023) while the eval and the rollout render
        # the event's -- the SFT would train on a prompt nothing else sees.
        from prob_token.chat_dates import MARK
        if MARK in str(getattr(tokenizer, "chat_template", "") or "") and \
                not any(self.todays):
            raise ValueError(
                "the chat template carries the event date (prob_token.chat_dates) "
                "but the SFT data has no 'today' column; rebuild it with "
                "make_gold_fold_data.py")
        self.end = end_of_turn(tokenizer, **self.chat_kwargs)
        self.answer_only = bool(config.get("answer_only", False))
        self.marker_only = bool(config.get("marker_only", False))
        # SFT HEAD LOSS (verl09_marker, PT_SFT_PATHWISE): each example also
        # carries its row's target (p_after by default) at the marker, read
        # from the build's jsonl beside the parquet. The jsonl is checked row
        # by row against the parquet so a reorder can never mislabel a chain.
        self.head_key = config.get("pt_head_target") or None
        self.head_p = None
        if self.head_key:
            side = _sidecar(parquet_files)
            if max_samples and max_samples > 0:
                side = side[:max_samples]
            if len(side) != len(df):
                raise ValueError(f"head target: jsonl has {len(side)} rows, parquet {len(df)}")
            for i, r in enumerate(side):
                if r["prompt"] != self.prompts[i] or r["response"] != self.responses[i]:
                    raise ValueError(f"head target: jsonl row {i} is not parquet row {i}")
            self.head_p = [float(r[self.head_key]) for r in side]
            self.marker_id = tokenizer.convert_tokens_to_ids(MARKER)
            if self.marker_id is None or self.marker_id == tokenizer.unk_token_id:
                raise ValueError("head target: the tokenizer has no <|prob|>")

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, i):
        ids, mask = encode(self.tokenizer, self.prompts[i], self.responses[i],
                           end=self.end, answer_only=self.answer_only,
                           marker_only=self.marker_only,
                           today=self.todays[i] or None, **self.chat_kwargs)
        if len(ids) > self.max_length:
            raise ValueError(f"example {i}: {len(ids)} tokens > max_length "
                             f"{self.max_length}; filter it at build time")
        out = {"input_ids": torch.tensor(ids, dtype=torch.long),
               "position_ids": torch.arange(len(ids), dtype=torch.long),
               "loss_mask": torch.tensor(mask, dtype=torch.long)}
        if self.head_p is not None:
            out["pt_target"] = head_target_row(ids, mask, self.marker_id, self.head_p[i])
        return out
