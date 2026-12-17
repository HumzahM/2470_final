"""The marker arm argues its way to a number; the eval must read it.

Job 310132 reported ``text  n=9  fmtfail 99.4%`` over 1,615 completions of
which 75.4% state a probability in words. ``parse_text`` demands the answer
span and the marker arm writes ``<probability><|prob|></probability>`` there,
so the text column measured the regex, not the arm -- and with it empty there
was no second channel to check the head against. These tests pin that the
prose channel exists, is scored for BOTH arms, and is carried per row.
"""
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from prob_token.scoring import parse_stated_probability

SRC = (pathlib.Path(__file__).resolve().parents[1]
       / "scripts" / "eval_market_update.py").read_text()


def test_the_prose_channel_is_scored():
    assert 'summary["prose"] = summarise(' in SRC


def test_the_prose_channel_is_not_gated_on_the_marker_arm():
    """Both arms, or the comparison is between different measurements."""
    i = SRC.index('summary["prose"] = summarise(')
    j = SRC.index("native = [None] * len(completions)")
    assert i < j, "prose must be scored before the is_marker branch"
    assert "if is_marker" not in SRC[i:j]


def test_the_prose_number_is_carried_per_row():
    assert '"p_prose": idx_prose[i][1],' in SRC


def test_the_prose_channel_uses_the_prose_parser_not_parse_text():
    block = SRC[SRC.index("idx_prose = ["):SRC.index('summary["prose"]')]
    assert "parse_stated_probability" in block
    assert "parse_text" not in block


def test_prose_is_a_channel_so_the_report_loop_must_accept_it():
    """NON_CHANNEL is the opt-out list; prose is a real summarise() dict."""
    reserved = re.search(r"NON_CHANNEL = frozenset\(\{([^}]*)\}\)", SRC)
    assert reserved is not None
    assert "prose" not in reserved.group(1)


def test_the_parser_reads_what_the_marker_arm_actually_writes():
    """The shape measured in 310132: markers sprayed through the prose."""
    chain = ("the previous price was 43<|prob|>,8<|prob|><|prob|>. "
             "Weighing the news, the probability of Yes is around 46.06%.\n"
             "</think>\n\n<probability><|prob|></probability>")
    assert parse_stated_probability(chain) == 0.4606


def test_a_truncated_chain_still_yields_its_number():
    """The 589 rows with no </think> have no answer span but do have prose."""
    assert parse_stated_probability(
        "I think this sits near 12% for now, though") == 0.12


# ── the readback guard ──────────────────────────────────────────────────
#
# Job 310132's counters were all healthy -- 1,615 values injected, hook
# fired, no passthrough -- while the vector being injected decoded to a
# constant. "The hook ran" and "the value reached the model" are different
# claims and only the first was ever checked.


def _const(name):
    """The constant's value, read without importing torch."""
    m = re.search(rf"^{name} = (.+)$", SRC, re.M)
    assert m, f"{name} must be a module-level constant so this can pin it"
    return eval(m.group(1))  # noqa: S307 - our own source, a literal
