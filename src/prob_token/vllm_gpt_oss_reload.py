"""Let vLLM 0.24 take RL weight updates for bf16 gpt-oss.

vLLM's MoE refactor (#41184) moved the expert parameters to
``mlp.experts.routed_experts.*``. Its gpt-oss loader remaps the old checkpoint
names on the quark path only (gpt_oss.py:639). The unquantized path,
``GptOssModel._load_weights_other``, still looks up
``layers.N.mlp.experts.w13_weight`` and raises KeyError. VeRL builds the
rollout from dummy weights and then pushes the actor's, so the first sync of
every gpt-oss RL job failed. The engine worker died, but the job then hung
with no output instead of exiting (347460, 347473-77: about 47 node-hours).

The patch applies the same remap to the bf16 path, in every vLLM process
(entry point ``vllm.general_plugins``, written by slurm_rl_verl09.sh). On
Hopper the bf16 experts run on Triton, whose kernel format is the checkpoint
layout, so ``param.copy_`` puts the update in the right place.
"""
from __future__ import annotations

OLD, NEW = ".mlp.experts.", ".mlp.experts.routed_experts."


def routed_name(name: str) -> str:
    if OLD in name and NEW not in name:
        return name.replace(OLD, NEW)
    return name


def _renamed(weights):
    for name, w in weights:
        yield routed_name(name), w


def register() -> None:
    from vllm.model_executor.models import gpt_oss

    cls = gpt_oss.GptOssModel
    orig = cls._load_weights_other
    if getattr(orig, "_pt_routed", False):
        return

    def _load_weights_other(self, *args, **kwargs):
        if "weights" in kwargs:
            kwargs["weights"] = _renamed(kwargs["weights"])
        else:  # (ep_rank_end, ep_rank_start, heads_per_rank, head_start, weights, mapping)
            args = list(args)
            args[4] = _renamed(args[4])
        return orig(self, *args, **kwargs)

    _load_weights_other._pt_routed = True
    cls._load_weights_other = _load_weights_other
