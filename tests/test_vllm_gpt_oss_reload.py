"""prob_token.vllm_gpt_oss_reload: RL weight sync for bf16 gpt-oss on vLLM 0.24."""
import importlib
import pathlib
import sys
import types


def _fake_vllm(monkeypatch):
    # The shape of vLLM 0.24's GptOssModel._load_weights_other: a params_dict
    # lookup on the incoming name, where the experts now live under routed_experts.
    class GptOssModel:
        params = {"layers.0.mlp.experts.routed_experts.w13_weight",
                  "layers.0.mlp.experts.routed_experts.w2_bias",
                  "layers.0.self_attn.sinks"}

        def _load_weights_other(self, ep_rank_end, ep_rank_start, heads_per_rank,
                                head_start, weights, stacked_params_mapping):
            loaded = set()
            for name, _ in weights:
                if name not in self.params:
                    raise KeyError(name)
                loaded.add(name)
            return loaded

    mod = types.ModuleType("vllm.model_executor.models.gpt_oss")
    mod.GptOssModel = GptOssModel
    for n in ("vllm", "vllm.model_executor", "vllm.model_executor.models"):
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.gpt_oss", mod)
    sys.modules["vllm.model_executor.models"].gpt_oss = mod
    return GptOssModel


def test_import_is_inert():
    sys.modules.pop("prob_token.vllm_gpt_oss_reload", None)
    m = importlib.import_module("prob_token.vllm_gpt_oss_reload")
    assert callable(m.register)


def test_sync_names_reach_the_routed_expert_params(monkeypatch):
    cls = _fake_vllm(monkeypatch)
    w = [("layers.0.mlp.experts.w13_weight", 1), ("layers.0.mlp.experts.w2_bias", 2),
         ("layers.0.self_attn.sinks", 3)]
    try:
        cls()._load_weights_other(0, 0, 0, 0, iter(w), [])
        raise AssertionError("the stand-in should reproduce the KeyError")
    except KeyError as e:
        assert "w13_weight" in str(e)
    from prob_token import vllm_gpt_oss_reload as p
    p.register()
    p.register()  # idempotent: one wrapper, not two
    got = cls()._load_weights_other(0, 0, 0, 0, iter(w), [])
    assert got == cls.params
    # already-routed names (a fixed vLLM) are left alone
    assert p.routed_name("layers.0.mlp.experts.routed_experts.w2_bias") == \
        "layers.0.mlp.experts.routed_experts.w2_bias"


def test_rl_launcher_loads_the_plugin_for_gpt_oss():
    s = (pathlib.Path(__file__).resolve().parents[1] / "pythia" / "slurm_rl_verl09.sh").read_text()
    assert "gpt_oss_reload = prob_token.vllm_gpt_oss_reload:register" in s
    assert '"model_type": *"gpt_oss"' in s
