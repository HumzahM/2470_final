"""Two failures that cost four jobs and 2,000 generated rows.

Job 309797 generated 2,000 completions, printed the reasoning stats, then
raised KeyError: 'format_fail' in the table loop -- a new top-level summary
key is not a scored channel. Jobs 309794/5/6 died in argparse because the
tied preflight was called without its required --examples.

Both are end-of-job and start-of-job paths that only run under conditions a
unit test can reproduce in milliseconds.
"""

import importlib.util
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _eval_mod():
    spec = importlib.util.spec_from_file_location(
        "_evalmkt_report", ROOT / "scripts" / "eval_market_update.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_evalmkt_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def _channel(**kw):
    d = {"n": 3, "format_fail": 0.0, "mae": 0.1, "mse": 0.02,
         "distinct": 3, "near_tenth": 0.0, "two_dp_or_fewer": 0.0,
         "median_pred": 0.5, "median_exact": 0.5}
    d.update(kw)
    return d


def test_the_report_survives_a_reasoning_entry():
    m = _eval_mod()
    summary = {
        m.RUN_META: {"n_truncated": 0, "max_new_tokens": 8192},
        "reasoning": {"n": 2000, "think_rate": 0.0,
                      "median_response_tokens": 11, "marker_rate": 0.0},
        "text": _channel(),
    }
    out = m.format_report(summary)
    assert "text" in out
    # the reasoning dict must not be rendered as though it were a channel
    assert "reasoning" not in out


def test_reasoning_is_declared_a_non_channel():
    m = _eval_mod()
    assert "reasoning" in m.NON_CHANNEL
    assert m.RUN_META in m.NON_CHANNEL


def test_every_non_channel_key_set_by_the_eval_is_declared():
    """Any top-level summary key must be a channel or declared non-channel.

    Catches the next one rather than this one: the failure mode is adding a
    diagnostic to `summary` and discovering it after generation.
    """
    m = _eval_mod()
    src = (ROOT / "scripts" / "eval_market_update.py").read_text()
    body = "\n".join(l.split("#")[0] for l in src.splitlines())
    keys = set(re.findall(r'summary\[\s*"([a-z_]+)"\s*\]\s*=', body))
    # "prose" is the number the chain argued its way to, scored for both
    # arms since 310132: see tests/test_market_eval_reads_the_prose_channel.
    channels = {"text", "prose", "native", "head"}
    assert keys <= channels | set(m.NON_CHANNEL), keys - channels - set(m.NON_CHANNEL)


