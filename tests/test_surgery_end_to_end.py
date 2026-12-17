"""Run the REAL surgery on tiny random models with REAL tokenizers.

Nothing exercised prepare_arm_checkpoints.py end to end, so when ab98746
(2026-11-06, "tests incomplete") removed `seed_for_codes` from ProbTokenSpec,
every surgery died in a TypeError before touching a weight and nothing
noticed for twelve days. Found when the gemma-4 port ran it.

Two shapes, because they take different code paths:

  gemma4  Gemma4ForConditionalGeneration: TIED embeddings, a vocab of exactly
          262,144 with NO padding (the marker forces a real resize), and
          hidden_size/vocab_size nested under text_config
  qwen3   Qwen3ForCausalLM: untied, 151,669 tokens over 151,936 padded rows,
          so the marker lands in spare rows -- the Qwen3-8B path

The tiny models are random; --skip-generation-check is passed because
"generates something" is meaningless for them. The real surgery job keeps it.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = pathlib.Path("/data/lab/prob_token/models")


#: What one parametrised case writes: a tiny base and its surgered copy,
#: each dominated by the REAL 152k-262k-row embedding. Measured ~100 MB per
#: model in bf16.
NEEDS_BYTES = 600 * 2 ** 20


def _tiny(kind: str, out: pathlib.Path) -> pathlib.Path:
    tf = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    # ROOM FIRST. This was the "intermittent" suite failure: /tmp on bll01 is
    # a shared 9.8 GB volume that sat at 97% full, so these writes failed or
    # passed depending on what other users had left there -- and the sync
    # gate refused once while a manual run a minute later passed. A skip
    # with the number in it is honest; a failure that depends on a stranger's
    # files is not a test result.
    free = shutil.disk_usage(out.parent).free
    if free < NEEDS_BYTES:
        pytest.skip(f"only {free // 2**20} MB free under {out.parent}; this "
                    f"test writes ~{NEEDS_BYTES // 2**20} MB")
    src = MODELS / {"gemma4": "gemma-4-26B-A4B-it", "qwen3": "Qwen3-8B"}[kind]
    if not (src / "config.json").exists():
        pytest.skip(f"no {src}")
    raw = json.loads((src / "config.json").read_text())
    if kind == "gemma4":
        raw["text_config"].update(
            hidden_size=64, intermediate_size=64, num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            num_attention_heads=2, num_key_value_heads=1,
            num_global_key_value_heads=1, head_dim=32, global_head_dim=32,
            num_experts=4, top_k_experts=2, moe_intermediate_size=32,
            hidden_size_per_layer_input=0)
        raw["vision_config"].update(
            hidden_size=32, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, head_dim=16,
            global_head_dim=16, position_embedding_size=256)
    else:
        raw.update(hidden_size=64, intermediate_size=64, num_hidden_layers=2,
                   num_attention_heads=2, num_key_value_heads=1, head_dim=32)
    out.mkdir()
    (out / "config.json").write_text(json.dumps(raw))
    try:
        cfg = tf.AutoConfig.from_pretrained(out)
    except Exception as e:                      # e.g. transformers 4.57 + gemma4
        pytest.skip(f"this transformers cannot build {kind}: {e}")
    torch.manual_seed(0)
    # bf16 on disk halves the footprint; the surgery upcasts on load.
    tf.AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).save_pretrained(out)
    tf.AutoTokenizer.from_pretrained(src).save_pretrained(out)
    for f in ("chat_template.jinja", "generation_config.json"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    return out


@pytest.mark.parametrize("kind", ["gemma4", "qwen3"])
def test_the_real_surgery_completes_and_writes_a_usable_config(kind, tmp_path):
    base = _tiny(kind, tmp_path / "base")
    out = tmp_path / "out"
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/prepare_arm_checkpoints.py"),
         "--base-model", str(base), "--out-dir", str(out),
         "--arms", "prob_marker", "--skip-generation-check"],
        capture_output=True, text=True, timeout=900)
    log = r.stdout + r.stderr
    assert r.returncode == 0, log[-3000:]
    for line in ("survives skip_special_tokens", "on disk: vocab_size"):
        assert line in log, f"missing check: {line}\n{log[-2000:]}"
    arm = next(p for p in out.iterdir() if p.is_dir())
    cfg = json.loads((arm / "config.json").read_text())
    vocab = (cfg.get("text_config") or {}).get("vocab_size") or cfg["vocab_size"]
    tok = json.loads((arm / "tokenizer.json").read_text())
    added = {t["content"] for t in tok.get("added_tokens", [])}
    assert "<|prob|>" in added
    n_tok = max(t["id"] for t in tok["added_tokens"]) + 1
    assert vocab >= n_tok, "config.json would let vLLM mask the marker"
    assert (arm / "prob_head.pt").exists()
