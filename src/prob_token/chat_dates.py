"""The event's own date in the chat template's "today" slot.

Two bases this project trains carry a date in their system header:

  Llama-3.1-8B-Instruct  "Cutting Knowledge Date: December 2023" and
      "Today Date: {date_string}", where date_string defaults to 26 Jul 2024.
      BOTH are set to the event's date (the cutoff by the user's choice).
  gpt-oss-20b            "Knowledge cutoff: 2024-06" and
      "Current date: " + strftime_now("%Y-%m-%d") -- the wall clock of
      whatever process renders the prompt.

Left alone, every gold event (all after both cutoffs) would be dated 2024-07-26
for Llama, and for gpt-oss the date the job happened to run, which also
differs between the chain sampler, the SFT, the rollout and the eval. Each
forecast is made at its event's ``window_start``, so that is "today".

Per-row kwargs cannot reach VeRL, which applies the template itself with one
global kwargs dict. So the date rides IN the first message as a ``today`` key
(ISO yyyy-mm-dd), and :func:`install` patches the model's template to read it
into its own slot. gpt-oss keeps its shipped knowledge cutoff; Llama's is
set to the same date.
Templates that never mention a date ignore the key; with no ``today`` the
patched template renders byte-identically to the stock one.
"""

from __future__ import annotations

import json
import pathlib

KEY = "today"
MARK = "prob_token.chat_dates"

# Llama: date_string is used at the top level, so setting it first suffices.
# The knowledge cutoff is set to the same date (the user's call, 2026-11-21):
# the model is told it knows everything up to the forecast's own day, so the
# shipped "December 2023" does not invite it to discount the news as future.
LLAMA_STOCK = '{%- if not date_string is defined %}'
LLAMA_CUTOFF_STOCK = '{{- "Cutting Knowledge Date: December 2023\\n" }}'
LLAMA_CUTOFF_PATCHED = ('{{- "Cutting Knowledge Date: " + (_pt_cutoff if _pt_cutoff is defined '
                        'else "December 2023") + "\\n" }}')
# v1 set only the date; kept so an installed v1 can be upgraded in place.
LLAMA_PREAMBLE_V1 = (
    "{#- " + MARK + ": the event's date from messages[0].today -#}\n"
    "{%- if messages and messages[0]['today'] is defined and messages[0]['today'] %}"
    "{%- set _pt = messages[0]['today'].split('-') %}"
    "{%- set date_string = _pt[2] ~ ' ' ~ ['Jan','Feb','Mar','Apr','May','Jun','Jul',"
    "'Aug','Sep','Oct','Nov','Dec'][_pt[1] | int - 1] ~ ' ' ~ _pt[0] %}"
    "{%- endif %}\n")
LLAMA_PREAMBLE = (
    "{#- " + MARK + " v2: the event's date from messages[0].today, as both "
    "today and the knowledge cutoff -#}\n"
    "{%- if messages and messages[0]['today'] is defined and messages[0]['today'] %}"
    "{%- set _pt = messages[0]['today'].split('-') %}"
    "{%- set date_string = _pt[2] ~ ' ' ~ ['Jan','Feb','Mar','Apr','May','Jun','Jul',"
    "'Aug','Sep','Oct','Nov','Dec'][_pt[1] | int - 1] ~ ' ' ~ _pt[0] %}"
    "{%- set _pt_cutoff = date_string %}"
    "{%- endif %}\n")

# gpt-oss: the date is computed inside a macro, so replace the expression
# itself; `messages` is a render variable and is visible in the macro.
GPTOSS_STOCK = 'strftime_now("%Y-%m-%d")'
GPTOSS_PATCHED = ("(messages[0]['today'] if (messages and messages[0]['today'] "
                  "is defined and messages[0]['today']) else strftime_now(\"%Y-%m-%d\"))")


def today_of(ev: dict) -> str | None:
    """The forecast's date, ISO yyyy-mm-dd: the event's window start, or a
    forecasting question's start date."""
    for k in ("window_start", "trigger_ts", "forecast_date"):
        v = ev.get(k)
        if v and len(str(v)) >= 10 and str(v)[4] == "-":
            return str(v)[:10]
    return None


def user_message(content: str, today: str | None = None) -> dict:
    m = {"role": "user", "content": content}
    if today:
        m[KEY] = today
    return m


def patch_template(t: str) -> tuple[str, str]:
    """(patched template, kind). kind is "none" when it carries no date."""
    if t.startswith(LLAMA_PREAMBLE_V1):          # upgrade v1 -> v2
        t = t[len(LLAMA_PREAMBLE_V1):]
    if t.startswith(LLAMA_PREAMBLE) or GPTOSS_PATCHED in t:
        return t, "already"
    if GPTOSS_STOCK in t:
        return t.replace(GPTOSS_STOCK, GPTOSS_PATCHED), "gpt-oss"
    if LLAMA_STOCK in t and "date_string" in t:
        if t.count(LLAMA_CUTOFF_STOCK) != 1:
            raise ValueError("Llama template without the stock cutoff line")
        return LLAMA_PREAMBLE + t.replace(LLAMA_CUTOFF_STOCK, LLAMA_CUTOFF_PATCHED), "llama"
    if "strftime_now" in t or "date_string" in t:
        raise ValueError("template carries a date this module does not know; "
                         "patch it by hand rather than train on a wrong date")
    return t, "none"


def install(model_dir) -> str:
    """Patch the template in a model dir, in place. Returns the kind.

    Writes the stock copy beside it once (chat_template.stock.jinja), so the
    patch is reversible and diffable.
    """
    d = pathlib.Path(model_dir)
    jin = d / "chat_template.jinja"
    if jin.exists():
        t = jin.read_text()
        new, kind = patch_template(t)
        if new != t:
            stock = d / "chat_template.stock.jinja"
            if not stock.exists():
                stock.write_text(t)
            jin.write_text(new)
    tc = d / "tokenizer_config.json"
    if tc.exists():
        cfg = json.loads(tc.read_text())
        t = cfg.get("chat_template")
        if isinstance(t, str):
            new, k2 = patch_template(t)
            if not jin.exists():
                kind = k2
            if new != t:
                cfg["chat_template"] = new
                tc.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    if not jin.exists() and not (tc.exists() and isinstance(
            json.loads(tc.read_text()).get("chat_template"), str)):
        raise FileNotFoundError(f"no chat template in {d}")
    return kind


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Patch a model's chat template to read the event date.")
    ap.add_argument("model_dir", nargs="+")
    a = ap.parse_args(argv)
    for m in a.model_dir:
        print(m, install(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
