"""The event's date reaches the template's own "today" slot."""
import pytest

from prob_token.chat_dates import (install, patch_template, today_of,
                                   user_message)

LLAMA = ('{%- if not date_string is defined %}{%- set date_string = "26 Jul 2024" %}'
         '{%- endif %}{{- "Cutting Knowledge Date: December 2023\\n" }}Today Date: '
         '{{ date_string }}\n{% for m in messages %}{{ m["content"] }}{% endfor %}')
GPTOSS = ('{%- macro sysmsg() -%}Knowledge cutoff: 2024-06\nCurrent date: '
          '{{- strftime_now("%Y-%m-%d") }}{%- endmacro -%}{{ sysmsg() }}|'
          '{% for m in messages %}{{ m["content"] }}{% endfor %}')


def render(t, msgs):
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment()
    env.globals["strftime_now"] = lambda f: "WALLCLOCK"
    return env.from_string(t).render(messages=msgs)


def test_today_of_uses_window_start():
    assert today_of({"window_start": "2025-11-17T22:30:08Z"}) == "2025-11-17"
    assert today_of({"trigger_ts": "2025-01-02T00:00:00Z"}) == "2025-01-02"
    assert today_of({}) is None


@pytest.mark.parametrize("stock,dated,undated", [
    (LLAMA, "Today Date: 07 Mar 2025", "Today Date: 26 Jul 2024"),
    (GPTOSS, "Current date:2025-03-07", "Current date:WALLCLOCK"),
])
def test_patch_reads_the_message_date_and_keeps_stock_otherwise(stock, dated, undated):
    t, kind = patch_template(stock)
    assert kind in ("llama", "gpt-oss")
    assert dated in render(t, [user_message("q", "2025-03-07")])
    assert render(t, [user_message("q")]) == render(stock, [user_message("q")])
    assert undated in render(t, [user_message("q")])
    assert patch_template(t) == (t, "already")

    # Llama's cutoff becomes the event's date; gpt-oss keeps its own.
    if kind == "llama":
        assert "Cutting Knowledge Date: 07 Mar 2025" in render(t, [user_message("q", "2025-03-07")])
        assert "Cutting Knowledge Date: December 2023" in render(t, [user_message("q")])
    else:
        assert "Knowledge cutoff: 2024-06" in render(t, [user_message("q", "2025-03-07")])


def test_v1_llama_patch_upgrades_to_v2():
    from prob_token.chat_dates import LLAMA_PREAMBLE_V1
    t, kind = patch_template(LLAMA_PREAMBLE_V1 + LLAMA)
    assert kind == "llama" and t == patch_template(LLAMA)[0]


def test_dateless_template_untouched_and_unknown_date_refused():
    assert patch_template("{{ messages[0]['content'] }}")[1] == "none"
    with pytest.raises(ValueError):
        patch_template("{{ strftime_now('%d') }}")


def test_install_keeps_a_stock_copy(tmp_path):
    (tmp_path / "chat_template.jinja").write_text(LLAMA)
    assert install(tmp_path) == "llama"
    assert (tmp_path / "chat_template.stock.jinja").read_text() == LLAMA
    assert install(tmp_path) == "already"
