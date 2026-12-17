"""The guard that would have caught the void sweep.

The ten-arm reward sweep ran to completion with a reward that was identical
across every rollout in each GRPO group, because the marker sat at response
token index 1. These tests pin the detection of that shape, so an SFT target
that trains the chain of thought away cannot pass silently again.

See notes/rl_invalidated_no_reasoning.md.
"""

import pathlib
import sys

import pytest

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from prob_token.scoring import MIN_MARKER_POSITION, reasoning_stats  # noqa: E402


class _Tok:
    """A tokenizer stub: one token per whitespace-separated piece.

    Real tokenisers split the marker into one piece, which is the only
    property reasoning_stats relies on, and it finds positions by encoding
    the PREFIX rather than scanning ids -- so a stub that never emits the
    marker's own id still exercises the real code path.
    """

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


TOK = _Tok()


def test_the_void_configuration_is_reported_as_gradient_dead():
    # The exact SFT target the sweep trained on, spaced so the stub can see
    # the pieces: the marker is the second token of the response.
    void = ["<probability> <|prob|> 0.424 </probability>"] * 8
    s = reasoning_stats(void, TOK)
    assert s["marker_pos_median"] < MIN_MARKER_POSITION
    assert s["gradient_dead"] is True
    assert s["think_rate"] == 0.0


def test_a_reasoning_response_is_not_gradient_dead():
    chain = " ".join(f"w{i}" for i in range(50))
    good = [f"<think> {chain} </think> <probability> <|prob|> 0.42 </probability>"] * 8
    s = reasoning_stats(good, TOK)
    assert s["gradient_dead"] is False
    assert s["marker_pos_min"] >= MIN_MARKER_POSITION
    assert s["think_rate"] == 1.0
    assert s["median_think_tokens"] == 50


def test_marker_position_is_the_minimum_not_the_mean():
    """One rollout that drops its chain must not be averaged away.

    A group where seven rollouts reason and one emits the marker immediately
    still has a gradient; the reverse -- seven immediate, one reasoning --
    does not, and a mean over positions would call both healthy.
    """
    chain = " ".join(f"w{i}" for i in range(50))
    reasoned = f"<think> {chain} </think> <probability> <|prob|> 0.42 </probability>"
    bare = "<probability> <|prob|> 0.42 </probability>"
    mostly_bare = reasoning_stats([bare] * 7 + [reasoned], TOK)
    assert mostly_bare["gradient_dead"] is True
    assert mostly_bare["marker_pos_min"] < MIN_MARKER_POSITION


def test_a_completion_with_no_marker_is_counted_not_positioned():
    s = reasoning_stats(["no probability here at all"], TOK)
    assert s["marker_rate"] == 0.0
    assert "marker_pos_min" not in s
    assert "gradient_dead" not in s


def test_empty_input_does_not_raise():
    assert reasoning_stats([], TOK) == {"n": 0}


@pytest.mark.parametrize("marker", ["<|prob|>", "<|prob_in|>"])
def test_the_marker_searched_for_is_the_one_passed(marker):
    text = f"<think> a b c </think> <probability> {marker} 0.5 </probability>"
    s = reasoning_stats([text], TOK, marker=marker)
    assert s["marker_rate"] == 1.0


# ── the off-by-one that let job 311016 through ──────────────────────────
#
# notes/rl_invalidated_no_reasoning.md states the invariant as "the marker is
# not at response position <= 2". That is one token short of the span it is
# about: this project's tokenizer splits <probability> into THREE pieces, so
# the marker sits at index 3 and a bound of 2 admits it. The tests above use
# a whitespace-splitting stub, which makes <probability> one token and so
# never reaches the boundary -- which is why the suite was green while the
# guard reported gradient_dead False for an 8-token response.

#: ['<', 'probability', '>'] under the real tokenizer, measured on
#: merged/...-step42-probin-hf. Hard-coded rather than loaded so this runs
#: without the 16GB checkpoint; test_the_real_tokenizer_still_splits_this_way
#: re-measures it when a checkpoint is available.
OPENING_TAG_PIECES = 3


class _PieceTok:
    """A stub that splits the opening tag the way the real one does."""

    def __call__(self, text, add_special_tokens=False):
        out = []
        for word in text.split():
            if word == "<probability>":
                out += ["<", "probability", ">"]
            else:
                out.append(word)
        return {"input_ids": out}


def test_the_marker_lands_at_the_opening_tags_width():
    bare = ["<probability> <|prob|> </probability>"] * 8
    s = reasoning_stats(bare, _PieceTok())
    assert s["marker_pos_median"] == OPENING_TAG_PIECES == 3


def test_a_marker_at_the_opening_tags_width_is_gradient_dead():
    """The exact shape of job 311016, which an RL run was queued against."""
    bare = ["<probability> <|prob|> </probability>"] * 8
    s = reasoning_stats(bare, _PieceTok())
    assert s["gradient_dead"] is True, (
        "position 3 must be dead: the three preceding tokens are a "
        "deterministic opening tag, so the head reads a prompt-only state")


def test_the_bound_is_inclusive():
    assert reasoning_stats(
        ["x " * MIN_MARKER_POSITION + "<|prob|>"] * 4, TOK
    )["gradient_dead"] is True


def test_one_token_past_the_bound_is_alive():
    """Not every tied head may be forbidden -- only the dead configuration."""
    s = reasoning_stats(
        ["x " * (MIN_MARKER_POSITION + 1) + "<|prob|>"] * 4, TOK)
    assert s["gradient_dead"] is False


# ── the think-rate condition, which length alone does not give ──────────

def test_a_long_response_with_no_chain_is_flagged():
    """Condition 1: a preamble past the bound still is not reasoning."""
    padded = ["word " * 200 + "<probability> <|prob|> </probability>"] * 8
    s = reasoning_stats(padded, _PieceTok())
    assert s["gradient_dead"] is False, "it is past the position bound"
    assert s["no_reasoning"] is True, "but it never thought"


def test_a_reasoning_response_is_not_flagged_as_unreasoning():
    chain = " ".join(f"w{i}" for i in range(50))
    good = [f"<think> {chain} </think> <probability> <|prob|> 0.42 </probability>"] * 8
    assert reasoning_stats(good, TOK)["no_reasoning"] is False


def test_job_311016s_measured_numbers_would_now_be_refused():
    """think_rate 0.0, median response 8 tokens, marker at index 3."""
    s = reasoning_stats(["<probability> <|prob|> </probability>"] * 1615,
                        _PieceTok())
    assert s["think_rate"] == 0.0
    assert s["no_reasoning"] is True
    assert s["gradient_dead"] is True


def test_the_real_tokenizer_still_splits_this_way():
    """Keeps OPENING_TAG_PIECES honest against the actual checkpoint.

    Skipped where the 16GB merged dir is not mounted, which is most machines;
    it runs on the cluster and on the lab tier, which is where a tokenizer
    change would land.
    """
    import os

    root = pathlib.Path(
        os.environ.get("PT_DURABLE", "/data/lab/prob_token")) / "merged"
    cands = sorted(root.glob("*step42*-hf")) if root.is_dir() else []
    if not cands:
        pytest.skip(f"no merged checkpoint under {root}")
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(str(cands[0]))
    pieces = tok("<probability>", add_special_tokens=False)["input_ids"]
    assert len(pieces) == OPENING_TAG_PIECES, (
        f"<probability> now tokenizes to {len(pieces)} pieces, so the marker "
        f"lands at index {len(pieces)} and MIN_MARKER_POSITION "
        f"({MIN_MARKER_POSITION}) no longer matches the answer span")


# ── the gate must be ON THE RL PATH, which is the note's actual lesson ───

class TestThePositionIsTheLastMarkers:
    """readout.anchor_positions takes tagged.max(dim=-1) -- the LAST marker --
    and read_probabilities defaults to which="last". This measured the FIRST
    one, and on the 316396 canary the two sat at 2.4% and 99.8% of the same
    responses: a median of 28 markers per chain, max 285."""

    def test_a_sprayed_early_marker_does_not_set_the_position(self):
        """THE BUG. One marker mid-prose and the answer at the end: the
        reported position must be the answer's, not the spray's."""
        chain = ("<think>" + "reasoning words " * 200 + " maybe <|prob|> here "
                 + "more reasoning " * 200 + "</think>"
                 "<probability><|prob|></probability>")
        out = reasoning_stats([chain], TOK)
        first = out["marker_pos_first_median"]
        last = out["marker_pos_median"]
        assert last > first * 1.5, (first, last)

    def test_an_early_spray_cannot_hide_a_dead_marker(self):
        """The other direction, and the dangerous one: a chain that sprays a
        marker late in a long preamble and then answers immediately after
        would have passed the gate on the spray's index."""
        class T:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": text.split()}
        chain = "word " * 500 + "<|prob|> <probability><|prob|></probability>"
        out = reasoning_stats([chain], T())
        # Both markers are late here, so the point is only that the LAST is
        # the one reported: it is at or after the first, never before.
        assert out["marker_pos_median"] >= out["marker_pos_first_median"]

    def test_the_spray_is_counted_so_it_can_be_reported(self):
        """The readout survives spraying; the SFT target does not. Training
        on a chain with 28 markers teaches 28 markers."""
        chain = "<think>a <|prob|> b <|prob|> c</think><probability><|prob|></probability>"
        out = reasoning_stats([chain], TOK)
        assert out["markers_per_response_median"] == 3
        assert out["markers_per_response_max"] == 3

    def test_a_single_marker_puts_first_and_last_together(self):
        chain = "<think>reasoned</think><probability><|prob|></probability>"
        out = reasoning_stats([chain], TOK)
        assert (out["marker_pos_median"]
                == out["marker_pos_first_median"])
        assert out["markers_per_response_median"] == 1
