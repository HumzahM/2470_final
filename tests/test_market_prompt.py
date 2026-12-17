"""The market prompt, and the opt-in variant aimed at over-updating.

data/market_prompt.py exists so that training and evaluation cannot drift
apart -- the arm comparison is measured through these exact strings. So a
new variant has to prove two things at once: that it changes what it means
to change, and that the DEFAULT still renders byte-for-byte what every
number already reported was measured under.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import market_prompt as mp  # noqa: E402




class TestTheAnchorVariantChangesOneSpanAndNothingElse:
    """Aimed at a measured defect, not a hunch.

    The baseline's update is directionally informative and about four times
    too large: rho(update, move) +0.098, sign agreement 53.2%, update sd
    0.1995 against the move's 0.1394, and the cross-fitted optimum is to
    keep a quarter of it (notes/market_benchmark_audit.md). The prompt it was
    trained and scored under says only "estimate what the market price was",
    which says nothing about how far prices usually travel.

    The default must stay byte-identical, because every number this project
    has reported was measured under it.
    """

    @staticmethod
    def _ev():
        return {"question": "Q?", "description": "D",
                "window_start": "2026-01-01T00:00:00Z",
                "window_end": "2026-01-04T00:00:00Z", "p_before": 0.33,
                "selected": [{"ts": "2026-01-02T00:00:00Z",
                              "headline": "H", "body": "B"}]}

    def test_the_default_is_byte_identical_to_no_variant(self):
        a = mp.build_prompt(self._ev(), 8, 100)
        b = mp.build_prompt(self._ev(), 8, 100, variant="none")
        assert a == b

    def test_the_clause_is_added_and_nothing_is_removed(self):
        plain = mp.build_prompt(self._ev(), 8, 100)
        anch = mp.build_prompt(self._ev(), 8, 100, variant="anchor")
        assert anch != plain
        assert mp.ANCHOR_CLAUSE in anch
        # Everything the plain prompt said is still said, in order.
        assert plain.replace(mp.BASELINE_INSTRUCTION, "") == \
            anch.replace(mp.ANCHOR_CLAUSE + " " + mp.BASELINE_INSTRUCTION, "")

    def test_the_format_sentence_stays_last(self):
        """It is what the parser depends on, and an 8B model weights the
        final instruction most. A calibration result confounded with a
        parsing result is not a result."""
        for arm in ("baseline", "prob_marker"):
            text = mp.instruction_for(arm, "anchor")
            assert text.rstrip().endswith("tags.")  # both arms, 2026-12-16
            assert text.index(mp.ANCHOR_CLAUSE) == 0

    def test_both_arms_get_the_clause(self):
        for arm in ("baseline", "prob_marker"):
            assert mp.ANCHOR_CLAUSE in mp.instruction_for(arm, "anchor")

    def test_it_quotes_no_corpus_statistic(self):
        """A number from the corpus would be tuning the prompt on the data,
        and the right number differs between the full corpus and the
        moved-market cut -- so a prompt carrying one would make the two
        conditions incomparable."""
        import re
        assert not re.search(r"\d", mp.ANCHOR_CLAUSE), mp.ANCHOR_CLAUSE

    def test_an_unknown_variant_is_refused(self):
        with pytest.raises(ValueError, match="unknown prompt variant"):
            mp.instruction_for("baseline", "calibrated")

    def test_the_launcher_puts_the_variant_in_the_result_name(self):
        src = (ROOT / "pythia" / "slurm_eval_market.sh").read_text()
        assert 'TAG="${TAG}-p${PROMPT_VARIANT}"' in src
        assert '--prompt-variant "${PROMPT_VARIANT}"' in src


class TestTheVariantSweepIsDataNotBranches:
    """Five clauses, one mechanism each, and a registry rather than ifs.

    The sweep exists because the first clause worked: it cut the update 4.2x
    and the raw MAE 16.5%. What it did NOT do was add information -- sign
    agreement went 0.574 -> 0.572 -- so the variants here are chosen to test
    different mechanisms, not to reword the same one:

      anchor     damp the magnitude
      symmetric  damp it without becoming timid (the anchor over-corrected
                 to a 0.0275 mean update against a 0.1620 mean move)
      priced_in  reason about surprise, which should move DIRECTION
      stepwise   commit to direction before magnitude
      market     forecast the consensus, not the truth
    """

    def test_every_variant_renders(self):
        for v in mp.PROMPT_VARIANTS:
            assert isinstance(mp.instruction_for("baseline", v), str)

    def test_the_registry_and_the_tuple_cannot_drift(self):
        assert mp.PROMPT_VARIANTS == ("none",) + tuple(mp.CLAUSES)

    def test_none_is_first_and_renders_the_bare_instruction(self):
        assert mp.PROMPT_VARIANTS[0] == "none"
        assert mp.instruction_for("baseline") == mp.BASELINE_INSTRUCTION

    @pytest.mark.parametrize("name", sorted(mp.CLAUSES))
    def test_no_clause_quotes_a_corpus_statistic(self, name):
        """A number from the data would tune the prompt on it, and the right
        number differs between the full corpus and the moved cut."""
        import re
        assert not re.search(r"\d", mp.CLAUSES[name]), mp.CLAUSES[name]

    @pytest.mark.parametrize("name", sorted(mp.CLAUSES))
    def test_every_clause_precedes_the_format_sentence(self, name):
        text = mp.instruction_for("baseline", name)
        assert text.startswith(mp.CLAUSES[name])
        assert text.endswith(mp.BASELINE_INSTRUCTION)

    @pytest.mark.parametrize("name", sorted(mp.CLAUSES))
    def test_every_clause_reaches_both_arms(self, name):
        for arm in ("baseline", "prob_marker"):
            assert mp.CLAUSES[name] in mp.instruction_for(arm, name)

    def test_the_clauses_are_distinct(self):
        assert len(set(mp.CLAUSES.values())) == len(mp.CLAUSES)

    def test_they_are_comparable_in_length(self):
        """A clause three times longer than another confounds the mechanism
        with how much text was added before the answer."""
        lens = [len(c) for c in mp.CLAUSES.values()]
        assert max(lens) / min(lens) < 2.0, dict(
            (k, len(v)) for k, v in mp.CLAUSES.items())


class TestASubDayHorizonIsVisibleInThePrompt:
    """At h6 both window edges fall on the same date.

    So the date-only rendering every earlier number was measured under asks
    "the price on 2026-03-20 was 0.330, estimate what it was on 2026-03-20"
    -- a question with no horizon in it. The horizon IS the experiment at
    h6: the ceiling on sign agreement is 0.720 there against 0.569 at h72,
    measured as the market's own first-hour reaction against the move at H.
    """

    @staticmethod
    def _ev(h=None):
        ev = {"question": "Q?", "description": "D",
              "window_start": "2026-03-20T03:10:35Z",
              "window_end": "2026-03-23T03:10:35Z", "p_before": 0.33,
              "selected": []}
        if h is not None:
            ev["horizon_hours"] = h
        return ev

    def test_a_day_or_more_still_renders_only_the_date(self):
        assert mp.window_stamp("2026-03-20T03:10:35Z", 72) == "2026-03-20"
        assert mp.window_stamp("2026-03-20T03:10:35Z", 24) == "2026-03-20"

    def test_a_missing_horizon_renders_only_the_date(self):
        """Every event built before this existed lacks nothing: the old
        corpora carry horizon_hours, but a hand-made dict may not, and it
        must not silently switch rendering."""
        assert mp.window_stamp("2026-03-20T03:10:35Z") == "2026-03-20"
        assert mp.window_stamp("2026-03-20T03:10:35Z", None) == "2026-03-20"

    def test_the_h72_prompt_is_byte_identical_with_and_without_the_field(self):
        assert mp.build_prompt(self._ev(72), 8, 100) == \
            mp.build_prompt(self._ev(), 8, 100)

    @pytest.mark.parametrize("h", [1, 3, 6, 12, 23])
    def test_a_sub_day_horizon_carries_the_time(self, h):
        assert mp.window_stamp("2026-03-20T03:10:35Z", h) == \
            "2026-03-20 03:10 UTC"

    def test_the_two_edges_differ_at_h6(self):
        ev = self._ev(6)
        ev["window_end"] = "2026-03-20T09:10:35Z"
        text = mp.build_prompt(ev, 8, 100)
        assert "03:10 UTC" in text and "09:10 UTC" in text

    def test_a_string_horizon_is_handled(self):
        """load_events reads JSON; a corpus could carry it as a string."""
        assert mp.window_stamp("2026-03-20T03:10:35Z", "6") == \
            "2026-03-20 03:10 UTC"
        assert mp.window_stamp("2026-03-20T03:10:35Z", "72") == "2026-03-20"


class TestTheReliabilityClauses:
    """The five clauses added 2026-11-16, aimed at the model's confidence in
    its own direction call rather than at how much the news justifies.

    The nine earlier clauses are all the latter. The h6 KL decomposition says
    the deficit comes from wrong-direction rows costing 170% against
    right-direction rows gaining 27%, so the axis that matters is reliability,
    not magnitude -- and the model already UNDER-moves relative to the
    realised move, so "move less" clauses are pushing on the wrong thing.
    """

    NEW = ("unreliable", "halfway", "expected", "abstain",
           "anchor_unreliable")

    @pytest.mark.parametrize("name", NEW)
    def test_it_is_registered(self, name):
        assert name in mp.CLAUSES
        assert name in mp.PROMPT_VARIANTS

    @pytest.mark.parametrize("name", NEW)
    def test_it_does_not_quote_an_error_RATE_even_in_words(self, name):
        """The digit test catches "40%"; it does not catch "wrong two times
        in five", which is the same corpus statistic smuggled past the
        regex. The right rate differs between the full corpus and the moved
        cut, so neither form may appear."""
        text = mp.CLAUSES[name].lower()
        for smuggled in ("two in five", "two times in five", "two thirds",
                         "a third of", "four in ten", "half the time",
                         "per cent", "percent", "two in three",
                         "one in three", "three in five"):
            assert smuggled not in text, f"{name} quotes a rate: {smuggled}"

    @pytest.mark.parametrize("name", NEW)
    def test_it_is_about_the_reported_price(self, name):
        """On-topic, but NOT required to name "the price you were given".

        The first version of this test did require that phrase, and two
        clauses failed it. The clauses were right and the test was wrong:
        forcing `unreliable` and `expected` to name the prior would make
        them restate `anchor`, which is the axis already swept, and the
        sweep would then be unable to separate the two. The prior is in the
        prompt regardless -- render_prior puts it there -- so a clause does
        not have to repeat it to act on it."""
        text = mp.CLAUSES[name].lower()
        assert "price" in text

    @pytest.mark.parametrize("name", ("halfway", "abstain",
                                      "anchor_unreliable"))
    def test_the_anchoring_ones_do_name_the_given_price(self, name):
        """These three tell the model what to do RELATIVE to the prior, so
        for them naming it is load-bearing."""
        assert "price you were given" in mp.CLAUSES[name].lower()

    def test_unreliable_does_not_simply_say_move_less(self):
        """It must name the failure mode, not restate `anchor`. If it says
        "move less" it is testing the axis that was already swept."""
        text = mp.CLAUSES["unreliable"].lower()
        assert "wrong" in text
        for magnitude_talk in ("only a little", "a small amount",
                               "small one", "few points"):
            assert magnitude_talk not in text

    def test_halfway_and_unreliable_differ_in_kind(self):
        """One states a fact about the model, the other gives it an
        instruction. Sweeping both separates "cannot act on it" from "was
        never told"."""
        u, h = mp.CLAUSES["unreliable"].lower(), mp.CLAUSES["halfway"].lower()
        assert "will often be wrong" in u
        assert "part of the way" in h
        assert "report the price you would defend" in u

    def test_abstain_licenses_an_unchanged_price(self):
        """The measured lever: rows the model leaves untouched already score
        exactly the do-nothing rule."""
        text = mp.CLAUSES["abstain"].lower()
        assert "unchanged" in text

    def test_expected_asks_for_an_average_not_a_point_guess(self):
        """KL is minimised by the conditional mean; no earlier clause says
        so."""
        text = mp.CLAUSES["expected"].lower()
        assert "average" in text

    def test_anchor_unreliable_carries_both_axes(self):
        text = mp.CLAUSES["anchor_unreliable"].lower()
        assert "only as far as" in text          # the anchor axis
        assert "misread" in text or "wrong" in text   # the reliability axis

    def test_anchor_unreliable_is_not_just_anchor(self):
        assert mp.CLAUSES["anchor_unreliable"] != mp.CLAUSES["anchor"]

    @pytest.mark.parametrize("name", NEW)
    def test_none_still_renders_without_it(self, name):
        """The condition every existing number was measured under must stay
        byte-identical however many variants are added."""
        assert mp.instruction_for("baseline") == mp.BASELINE_INSTRUCTION
        assert mp.CLAUSES[name] not in mp.instruction_for("baseline")


class TestTheOracleDirectionDiagnostic:
    """The one prompt facility that reads the TARGET.

    These tests are mostly about containment: the sentence must appear only
    when asked, say which way the price went, and never be reachable by
    accident -- because a run carrying it is permanently starred and must not
    be confused later with a clean one.
    """

    def test_it_is_absent_unless_asked(self):
        """Every number recorded before this existed came from a prompt
        without it, so the default has to reproduce them byte for byte."""
        for variant in mp.PROMPT_VARIANTS:
            assert mp.instruction_for("baseline", variant) == \
                mp.instruction_for("baseline", variant, oracle_direction=None)
            assert "did in fact move" not in \
                mp.instruction_for("baseline", variant)

    @pytest.mark.parametrize("d", ["up", "down"])
    def test_it_names_the_direction(self, d):
        got = mp.instruction_for("baseline", "anchor", oracle_direction=d)
        assert f"move {d} over this window" in got
        other = "down" if d == "up" else "up"
        assert f"move {other}" not in got

    def test_a_flat_move_is_refused_rather_than_labelled(self):
        """A flat move has no direction. Accepting it under a third label
        would put rows in the diagnostic that the diagnostic cannot speak
        about; the eval drops them instead."""
        for bad in ["flat", "none", "", "UP", None]:
            with pytest.raises((ValueError, TypeError)):
                mp.oracle_sentence(bad)

    def test_the_format_sentence_still_comes_last(self):
        """The whole reason instruction_for orders things the way it does: an
        8B model's format compliance drops when the probability-tag sentence
        is not the final instruction, which would confound a magnitude result
        with a parsing one."""
        got = mp.instruction_for("baseline", "anchor", oracle_direction="up")
        assert got.rstrip().endswith("</probability> tags.")

    def test_it_precedes_the_clause_it_reframes(self):
        got = mp.instruction_for("baseline", "anchor", oracle_direction="up")
        assert got.index("did in fact move") < got.index(mp.CLAUSES["anchor"])

    def test_it_reaches_the_built_prompt(self):
        ev = {"question": "q", "description": "d",
              "window_start": "2026-01-01T00:00:00Z",
              "window_end": "2026-01-01T06:00:00Z", "horizon_hours": 6,
              "p_before": 0.4, "selected": []}
        assert "did in fact move down" in mp.build_prompt(
            ev, 8, 2000, "baseline", None, variant="anchor",
            oracle_direction="down")
        assert "did in fact move" not in mp.build_prompt(
            ev, 8, 2000, "baseline", None, variant="anchor")

    def test_it_does_not_leak_the_magnitude(self):
        """It gives the SIGN and nothing else. If it quoted a size the
        diagnostic would answer its own question."""
        s = mp.oracle_sentence("up")
        assert not any(c.isdigit() for c in s), s
