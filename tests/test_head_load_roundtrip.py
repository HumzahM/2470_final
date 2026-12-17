"""Every head that can be SAVED must load back through the inference path.

Job 294767 died on

    KeyError: unknown encoder 'scalar_sigmoid';
              known: [... 'scalar_logit']

`infer_readout.load_head` re-enumerated the head variants by hand --
bucket_<N>, digits_bX_dY, else EncoderSimilarityHead(build_encoder(variant))
-- and ScalarSigmoidHead was never added, so it fell through to the ENCODER
registry, a different namespace entirely. The sigmoid arm had been the
project default for weeks and the inference path could never load it.

heads.build_from_spec exists precisely to be the ONE dispatch, and its
docstring already describes this failure: it was fixed in
actor_readout._load_head after the same KeyError, and infer_readout was the
THIRD copy, which never got it. Its docstring even claimed the construction
matched diagnose_head.py "so a head cannot be rebuilt two different ways",
while being a separate implementation that could -- and did -- drift.

So this test does not check the dispatch's membership. It ROUND-TRIPS every
head in the registry: construct, save a spec the way the fitters do, load it
back through the inference entry point, and compare outputs. A fourth copy,
or a seventh head, is covered without editing this file.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from prob_token.heads import HEADS, build_from_spec  # noqa: E402
from prob_token.infer_readout import load_head  # noqa: E402

H = 64

#: variant strings the fitters actually write, one per head family.
VARIANTS = [
    "scalar_sigmoid",
    "mlp_sigmoid_w32",
]
#: Specs a checkpoint written BEFORE the non-sigmoid heads were removed can
#: still carry. Loading one must RAISE with a message saying so, rather than
#: falling through to an encoder registry -- the fallback is what let a
#: 1001-way classifier reach a tied arm that cannot invert one (job 299651).
RETIRED_VARIANTS = [
    "beta",
    "bucket",
    "bucket_1001",
    "bittoken",
    "digits_b10_d3",
    "fourier_series",
    "scalar_logit",
]


def _save(tmp_path, variant, n_buckets=1001):
    spec = {"variant": variant, "hidden_size": H, "n_buckets": n_buckets,
            "temperature": None, "objective": "mse", "anchor_text": None}
    head = build_from_spec(spec)
    spec["class"] = type(head).__name__
    p = tmp_path / f"prob_head_{variant}.pt"
    torch.save({"head": head.state_dict(), "spec": spec}, p)
    return p, head


def test_the_variant_list_covers_the_registry():
    """Every registered head family appears in VARIANTS, so adding one
    without a round-trip test fails here rather than in RL."""
    import sys as _s
    import pathlib as _p
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1] / "src"))
    from prob_token.heads import HEADS

    covered = set()
    for v in VARIANTS:
        covered.add(v.split("_w")[0] if v.startswith("mlp_sigmoid") else v)
    assert set(HEADS) <= covered, sorted(set(HEADS) - covered)


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_saved_head_loads_back_through_the_inference_path(tmp_path, variant):
    path, original = _save(tmp_path, variant)
    loaded, spec = load_head(path)
    assert type(loaded) is type(original), (
        f"{variant} saved as {type(original).__name__} but loaded as "
        f"{type(loaded).__name__}"
    )
    assert spec["variant"] == variant


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_loaded_head_reproduces_the_saved_one(tmp_path, variant):
    """Same class is not enough: the WEIGHTS must come back too."""
    torch.manual_seed(0)
    path, original = _save(tmp_path, variant)
    loaded, _ = load_head(path)
    x = torch.randn(5, H)
    with torch.no_grad():
        a = original(x).probability
        b = loaded(x).probability
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_load_head_does_not_re_enumerate_variants():
    """The structural fix: one dispatch, not a fourth hand-written copy."""
    src = (pathlib.Path(__file__).resolve().parents[1] / "src"
           / "prob_token" / "infer_readout.py").read_text()
    body = src[src.index("def load_head("):]
    body = body[:body.index("\ndef ")] if "\ndef " in body else body
    # Comments stripped first: the explanation inside load_head QUOTES the
    # dangerous expressions in order to describe the bug, and an earlier
    # version of this test matched that prose instead of the code.
    body = "\n".join(l for l in body.splitlines()
                     if not l.lstrip().startswith("#"))
    assert "build_from_spec" in body
    for leaked in ("digits_b(", "bucket_(", "build_encoder("):
        assert leaked not in body, (
            f"load_head still dispatches on {leaked!r}; that is the duplicate "
            "enumeration that let scalar_sigmoid fall through to the encoder "
            "registry"
        )


def test_a_head_without_a_spec_says_so_rather_than_guessing(tmp_path):
    from prob_token.infer_readout import NativeReadoutUnavailable
    p = tmp_path / "weights_only.pt"
    torch.save({"head": {}}, p)
    with pytest.raises(NativeReadoutUnavailable):
        load_head(p)




@pytest.mark.parametrize("variant", RETIRED_VARIANTS)
def test_a_retired_variant_raises_instead_of_falling_through(variant):
    """A checkpoint written before the non-sigmoid heads were removed must
    fail LOUDLY. The old fallback was
    ``EncoderSimilarityHead(build_encoder(variant))``, and falling through to
    it is how a 1001-way classifier reached a tied arm that cannot invert
    one -- job 299651 staged 16G and died on

        size mismatch for proj.weight: copying a param with shape
        [1001, 4096], the shape in current model is [1, 4096]
    """
    import pathlib as _p
    import sys as _s
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1] / "src"))
    from prob_token.heads import build_from_spec

    with pytest.raises(ValueError, match="unknown head variant"):
        build_from_spec({"variant": variant, "hidden_size": H})


def test_the_message_says_what_to_do_about_it():
    """"unknown variant" alone sends the reader looking for a typo. The
    checkpoint is not malformed -- it predates the removal and needs
    refitting."""
    import pathlib as _p
    import sys as _s
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1] / "src"))
    from prob_token.heads import build_from_spec

    with pytest.raises(ValueError) as exc:
        build_from_spec({"variant": "bucket_1001", "hidden_size": H})
    msg = str(exc.value)
    assert "refitted" in msg
    assert "scalar_sigmoid" in msg
