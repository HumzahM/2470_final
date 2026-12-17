"""readout_check's summary separates fidelity from forecasting."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rc", ROOT / "scripts/readout_check.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def test_a_perfect_reader_has_zero_error_and_the_texts_score():
    own = [0.2, 0.5, 0.7, 0.9]
    pa = [0.3, 0.6, 0.8, 0.95]
    pb = [0.1, 0.4, 0.5, 0.6]
    s = rc.summarize(own, own, pa, pb)
    assert s["rms_vs_own"] == 0 and abs(s["corr_vs_own"] - 1) < 1e-12
    assert s["kl_hold"] == s["own_kl_hold"]


def test_a_reader_of_the_truth_beats_the_text_but_not_on_fidelity():
    own = [0.2, 0.5, 0.7, 0.9]
    pa = [0.3, 0.6, 0.8, 0.95]
    pb = [0.1, 0.4, 0.5, 0.6]
    s = rc.summarize(pa, own, pa, pb)
    assert s["kl_hold"] < s["own_kl_hold"]
    assert s["rms_vs_own"] > 0.05
