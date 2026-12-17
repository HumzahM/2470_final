"""prob_token_metadata.json must describe the head prob_head.pt ACTUALLY holds.

On 2026-10-27 it did not, and the cost was a wrong experimental claim rather
than a wrong run. The warm start's metadata said

    head: {type: "bucket", n_buckets: 1001, parameters: 4109289,
           path: "prob_head.pt"}

because that is what the arm builder created at surgery time on 2026-10-16.
On 2026-10-26 fit_prob_head.py overwrote prob_head.pt with a 131,102-parameter
FactorizedDigitHead and left the metadata alone. The LOADER was fine -- the
fitted file carries its own `spec`, which is exactly why that spec exists --
so no run was ever misconfigured. What broke was the description: reading the
metadata, I overrode a correct "digit arm" label with "bucket arm" and
reported two RL arms as running a categorical 1001-way readout that is not in
any running arm at all.

So the fix is checked here: refitting the head the metadata points at must
update the metadata, and must keep the surgery record for provenance.
"""

from __future__ import annotations

import json
import pathlib
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def _load_refresher():
    import importlib
    mod = importlib.import_module("fit_prob_head")
    return mod._refresh_surgery_metadata


class _Args:
    def __init__(self, variant, objective="mse"):
        self.variant = variant
        self.objective = objective


def _surgery_metadata(tmp_path, path="prob_head.pt"):
    meta = {
        "arm": "prob_marker",
        "marker": "<|prob|>",
        "new_token_id_min": 151669,
        "head": {"type": "bucket", "n_buckets": 1001,
                 "parameters": 4109289, "path": path},
    }
    (tmp_path / "prob_token_metadata.json").write_text(json.dumps(meta))
    return meta


def test_refitting_the_default_head_updates_the_metadata(tmp_path):
    from prob_token.heads import ScalarSigmoidHead

    _surgery_metadata(tmp_path)
    head = ScalarSigmoidHead(16)
    _load_refresher()(tmp_path, tmp_path / "prob_head.pt", head,
                      _Args("scalar_sigmoid"))

    meta = json.loads((tmp_path / "prob_token_metadata.json").read_text())
    assert meta["head"]["type"] == "scalar_sigmoid"
    assert meta["head"]["class"] == "ScalarSigmoidHead"
    assert meta["head"]["parameters"] == sum(q.numel() for q in head.parameters())
    assert meta["head"]["parameters"] != 4109289, (
        "the stale bucket parameter count survived the refresh"
    )
    # Provenance is KEPT, not discarded: only the readout was refitted, while
    # the embedding row and the token id still come from the surgery.
    assert meta["surgery_head"]["type"] == "bucket"
    assert meta["arm"] == "prob_marker" and meta["new_token_id_min"] == 151669


def test_an_alternative_head_does_not_claim_the_default_slot(tmp_path):
    """--out prob_head_beta.pt must not rewrite prob_head.pt's record.

    Overwriting the default's description with an alternative readout's would
    be the same misdescription in the other direction, and the warm-start
    directory holds six heads against one metadata file.
    """
    from prob_token.heads import ScalarSigmoidHead

    _surgery_metadata(tmp_path)
    _load_refresher()(tmp_path, tmp_path / "prob_head_scalar_sigmoid_mse.pt",
                      ScalarSigmoidHead(16), _Args("scalar_sigmoid"))
    meta = json.loads((tmp_path / "prob_token_metadata.json").read_text())
    assert meta["head"]["type"] == "bucket", (
        "a non-default --out rewrote the default head's record"
    )
    assert "surgery_head" not in meta


def test_a_second_refit_keeps_the_original_surgery_record(tmp_path):
    """Refitting twice must not overwrite surgery_head with the first refit."""
    from prob_token.heads import ScalarSigmoidHead

    _surgery_metadata(tmp_path)
    refresh = _load_refresher()
    out = tmp_path / "prob_head.pt"
    refresh(tmp_path, out, ScalarSigmoidHead(16), _Args("scalar_sigmoid"))
    refresh(tmp_path, out, ScalarSigmoidHead(32), _Args("scalar_sigmoid"))
    meta = json.loads((tmp_path / "prob_token_metadata.json").read_text())
    assert meta["surgery_head"]["type"] == "bucket", meta["surgery_head"]


def test_missing_metadata_is_not_an_error(tmp_path):
    """A model built without vocabulary surgery has no such file."""
    from prob_token.heads import ScalarSigmoidHead
    _load_refresher()(tmp_path, tmp_path / "prob_head.pt",
                      ScalarSigmoidHead(8), _Args("scalar_sigmoid"))
    assert not (tmp_path / "prob_token_metadata.json").exists()


def test_the_fitted_head_file_carries_its_own_spec():
    """The loader must never need the metadata, which is why it was never wrong.

    This is the property that kept the stale json from corrupting a run, so it
    is worth pinning separately from the refresh above.
    """
    from prob_token.heads import ScalarSigmoidHead
    import prob_token.heads as H

    head = ScalarSigmoidHead(16)
    payload = {"head": head.state_dict(),
               "spec": {"variant": "scalar_sigmoid", "hidden_size": 16,
                        "n_buckets": 1001, "class": "ScalarSigmoidHead",
                        "anchor_text": None, "temperature": None}}
    rebuilt = H.build_from_spec(payload["spec"])
    assert type(rebuilt).__name__ == "ScalarSigmoidHead"
    rebuilt.load_state_dict(payload["head"])
    x = torch.randn(4, 16)
    with torch.no_grad():
        assert torch.allclose(rebuilt(x).probability, head(x).probability)
