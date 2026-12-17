"""PT_STOP_AFTER_THINK: the answer tag counts only after </think>."""
from prob_token.pt_rl_signals import (MARKER_TOKEN, answer_cut, cut_ids_at_answer,
                                      force_marker_text)

MID = "<think>I must end with <probability> later. Thinking more.</think>\n\nSolution: 0.4\n\n"
FULL = MID + "<probability>0.4</probability>"


def test_answer_cut_skips_the_tag_inside_think():
    end = answer_cut(FULL)
    assert FULL[:end] == MID + "<probability>"
    assert answer_cut("<think>... <probability> ...") is None
    assert answer_cut("no think <probability>0.3</probability>") is None


def test_force_marker_text_flag_off_is_unchanged(monkeypatch):
    monkeypatch.delenv("PT_STOP_AFTER_THINK", raising=False)
    # the old behaviour: a completion that already stopped at the mid-think tag
    c = "<think>I must end with <probability>"
    out, kind = force_marker_text(c, "think")
    assert kind == "tag" and out == c + MARKER_TOKEN


def test_force_marker_text_flag_on(monkeypatch):
    monkeypatch.setenv("PT_STOP_AFTER_THINK", "1")
    out, kind = force_marker_text(FULL, "think")
    assert kind == "tag" and out == MID + "<probability>" + MARKER_TOKEN
    # never closed: falls back to closing the block (budget)
    out, kind = force_marker_text("<think>I must end with <probability> and ran out", "think")
    assert kind == "budget" and out.endswith("</think>\n\n<probability>" + MARKER_TOKEN)


def _char_tok(text):
    return list(text)          # one "token" per char: decode = "".join


def _chunk_tok(text, n):
    return [text[i:i + n] for i in range(0, len(text), n)]


def test_cut_ids_char_tokens():
    ids = _char_tok(FULL)
    kept, frag = cut_ids_at_answer(ids, "".join)
    assert "".join(kept) + frag == MID + "<probability>" and frag == ""


def test_cut_ids_tag_split_across_tokens():
    # chunks of 7 make the token holding the tag's end also hold "0.4..."
    for n in (3, 5, 7, 11):
        ids = _chunk_tok(FULL, n)
        kept, frag = cut_ids_at_answer(ids, "".join)
        assert "".join(kept) + frag == MID + "<probability>"
        assert "".join(kept) == "".join(ids[: len(kept)])


def test_cut_ids_none_without_post_think_tag():
    assert cut_ids_at_answer(_char_tok("<think>x <probability> y"), "".join) is None


def test_ban_marker_flag_and_params(monkeypatch):
    from prob_token.pt_rl_signals import MARKER_BAN_BIAS, ban_marker, marker_ban_params
    monkeypatch.delenv("PT_BAN_MARKER", raising=False)
    assert ban_marker()                      # on by default
    monkeypatch.setenv("PT_BAN_MARKER", "0")
    assert not ban_marker()
    assert marker_ban_params(100352) == {"logit_bias": {100352: MARKER_BAN_BIAS}}
    assert MARKER_BAN_BIAS <= -100


def test_ban_params_are_vllm_sampling_params():
    """The keys must be SamplingParams fields (VeRL passes the dict as **kwargs)."""
    from prob_token.pt_rl_signals import marker_ban_params
    # vLLM is not installed locally; the field list is pinned from v0.24.0/v0.33.0
    # vllm/sampling_params.py (logit_bias: dict[int, float] | None).
    assert set(marker_ban_params(1)) <= {"logit_bias"}
