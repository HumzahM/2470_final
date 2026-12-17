"""With PT_REFIT, the pathwise term differentiates through the step's refit head."""
import types

import pytest

torch = pytest.importorskip("torch")

from prob_token import verl09_marker as vm  # noqa: E402


class _Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 1)


def test_newest_refit_head_is_loaded_and_frozen(tmp_path, monkeypatch):
    monkeypatch.setenv("PT_REFIT", "1")
    monkeypatch.setenv("PT_REFIT_DIR", str(tmp_path))
    eng = types.SimpleNamespace(_pt_head=_Head())
    with pytest.raises(RuntimeError):
        vm._pathwise_head(eng)
    for k, b in ((0, 1.0), (2, 3.0), (10, 7.0)):
        h = _Head()
        with torch.no_grad():
            h.proj.bias.fill_(b)
        torch.save({"head": h.state_dict()}, tmp_path / f"prob_head_pathwise_s{k}.pt")
    got = vm._pathwise_head(eng)
    assert float(got.proj.bias) == 7.0            # s10, numerically newest (not s2)
    assert not any(p.requires_grad for p in got.parameters())
    assert float(eng._pt_head.proj.bias) != 7.0   # the frozen SFT head is untouched
    assert vm._pathwise_head(eng) is got          # cached until a newer step


def test_without_refit_the_frozen_head_is_used(monkeypatch):
    monkeypatch.delenv("PT_REFIT", raising=False)
    eng = types.SimpleNamespace(_pt_head=_Head())
    assert vm._pathwise_head(eng) is eng._pt_head
