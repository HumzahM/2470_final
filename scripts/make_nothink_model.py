#!/usr/bin/env python3
"""Copy a Qwen3 model dir with thinking pinned OFF in its chat template.

The reasoning-mode ablation (2026-12-15): does the marker arm beat text RL on
Qwen3-8B because Qwen thinks? Every stage renders prompts through the model's
own chat template (vLLM sampling and eval, VeRL rollouts, the head/query
fits), so pinning ``enable_thinking = false`` at the top of the template turns
thinking off everywhere at once, with no per-script flag that one of them
could miss. The template then puts "<think>\\n\\n</think>\\n\\n" in the
generation prompt and the model answers in prose, which
``prob_token.pt_rl_signals.answer_style`` reads as "plain".

Weights are copied, not linked: the query install writes into
model.safetensors of the staged copy.

    python scripts/make_nothink_model.py SRC DST
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from prob_token.pt_rl_signals import NO_THINK_PIN  # noqa: E402


def pin(template: str) -> str:
    if NO_THINK_PIN in template:
        return template
    if "enable_thinking" not in template:
        raise SystemExit("FATAL: template has no enable_thinking switch; not a Qwen3 template")
    return NO_THINK_PIN + "\n" + template


def main(src: str, dst: str) -> None:
    s, d = pathlib.Path(src), pathlib.Path(dst)
    if d.exists():
        raise SystemExit(f"FATAL: {d} exists")
    shutil.copytree(s, d)
    n = 0
    j = d / "chat_template.jinja"
    if j.exists():
        j.write_text(pin(j.read_text())); n += 1
    tc = d / "tokenizer_config.json"
    cfg = json.loads(tc.read_text())
    if isinstance(cfg.get("chat_template"), str):
        cfg["chat_template"] = pin(cfg["chat_template"]); n += 1
        tc.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    if n == 0:
        raise SystemExit(f"FATAL: no chat template found in {s}")
    print(f"{d}: pinned enable_thinking=false in {n} template(s)")


if __name__ == "__main__":
    main(*sys.argv[1:])
