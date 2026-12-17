"""Chain sampling for the market SFT warm start.

The k=1 n=100 smoke test (jobs 309813/309814) wrote 100 of 100 baseline
events and 3 of 100 marker events. Both numbers were defects, and neither was
visible from the script: the marker arm's answer is read from its head and the
script looked for it in the text, and the tied channel's hook was never
installed so the prior never reached the model. These tests pin both, plus the
selection rule that decides what a target says.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from sample_belief_reasoning import best_of_k, main  # noqa: E402


class TestBestOfK:
    """The selection rule, which decides what every target says."""

    def test_the_closest_candidate_wins(self):
        chosen, _, _ = best_of_k(
            owner=[0, 0, 0], answers=[0.10, 0.45, 0.80],
            texts=["a", "b", "c"], targets=[0.50])
        err, val, text = chosen[0]
        assert text == "b"
        assert val == pytest.approx(0.45)
        assert err == pytest.approx(0.05)

    def test_the_chain_is_written_unmodified(self):
        """The target is the chain's own text and its own answer. Replacing
        the answer with p_after would make the chain argue to one number
        while the supervision says another."""
        chosen, _, _ = best_of_k(
            owner=[0], answers=[0.30], texts=["<think>...</think>0.30"],
            targets=[0.90])
        err, val, text = chosen[0]
        assert text == "<think>...</think>0.30"
        assert val == pytest.approx(0.30)      # NOT 0.90
        assert err == pytest.approx(0.60)

    def test_unreadable_candidates_are_skipped_not_scored(self):
        chosen, _, n = best_of_k(
            owner=[0, 0], answers=[None, 0.40], texts=["bad", "ok"],
            targets=[0.50])
        assert chosen[0][2] == "ok"
        assert n[0] == 1

    def test_an_event_with_no_readable_candidate_is_absent(self):
        """Absent, not present-with-a-default. A defaulted row would enter
        the SFT set as a target nobody produced."""
        chosen, k1, n = best_of_k(owner=[0, 0], answers=[None, None],
                                  texts=["x", "y"], targets=[0.5])
        assert chosen == {} and n == {} and k1 == []

    def test_candidates_are_grouped_by_their_own_event(self):
        """owner is the join. Getting it wrong would hand one event's chain
        to another event's prompt, which no later check would catch."""
        chosen, _, _ = best_of_k(
            owner=[0, 1, 0, 1], answers=[0.10, 0.90, 0.49, 0.55],
            texts=["a0", "b0", "a1", "b1"], targets=[0.50, 0.95])
        assert chosen[0][2] == "a1"
        assert chosen[1][2] == "b0"

    def test_the_k1_reference_is_the_first_READABLE_candidate(self):
        """Not candidate 0. If candidate 0 is unreadable then k=1 would have
        produced nothing for this event, and scoring it as if k=1 had the
        second candidate credits best-of-k with an event it never had."""
        _, k1, _ = best_of_k(owner=[0, 0], answers=[None, 0.40],
                             texts=["bad", "ok"], targets=[0.50])
        assert k1 == [pytest.approx(0.10)]

    def test_k1_error_is_never_better_than_the_chosen_error(self):
        chosen, k1, _ = best_of_k(
            owner=[0, 0, 0], answers=[0.90, 0.55, 0.20],
            texts=["a", "b", "c"], targets=[0.50])
        assert chosen[0][0] <= k1[0]

    def test_one_k1_entry_per_KEPT_event(self):
        """So the two means printed in the log are over the same events."""
        chosen, k1, _ = best_of_k(
            owner=[0, 1, 2], answers=[0.4, None, 0.6],
            texts=["a", "b", "c"], targets=[0.5, 0.5, 0.5])
        assert len(k1) == len(chosen) == 2


class TestTheArgumentGatesFailBeforeTheGPU:
    """Every one of these used to be answerable only after a model was
    staged and loaded; job 309812 spent 41 minutes of H200 on one of them."""

    def _argv(self, **over):
        argv = ["--model", "/nonexistent", "--arm", "prob_marker",
                "--prior", "tied", "--events", "/nonexistent.jsonl",
                "--out", "/tmp/unused.jsonl"]
        for k, v in over.items():
            argv += [f"--{k.replace('_', '-')}", v]
        return argv

class TestCandidateAnswers:
    """Each arm's number is stated in a different place, and reading the
    wrong one is what dropped 97 of 100 marker chains."""

    MARKER_CHAIN = ("<think>... so around 60% probability.</think>"
                    "<probability><|prob|></probability>")

    def test_the_baseline_answer_is_the_decimal_in_its_span(self):
        from sample_belief_reasoning import candidate_answers
        got = candidate_answers(
            ["<think>maybe 0.2</think><probability>0.44</probability>"],
            "baseline")
        assert got == [pytest.approx(0.44)]

    def test_a_well_formed_marker_candidate_is_READABLE(self):
        """THE BUG. parse_text returns None for a bare marker by design, so
        reading the marker arm that way counts every CORRECT candidate as
        unreadable."""
        from sample_belief_reasoning import candidate_answers
        assert candidate_answers([self.MARKER_CHAIN], "prob_marker") == [
            pytest.approx(0.60)]

    def test_the_same_candidate_is_unreadable_as_a_baseline_one(self):
        """Pins that the two readings genuinely differ, so the branch is
        load-bearing rather than decoration."""
        from sample_belief_reasoning import candidate_answers
        assert candidate_answers([self.MARKER_CHAIN], "baseline") == [None]

    def test_one_answer_per_candidate_in_order(self):
        """best_of_k joins answers to candidates positionally through
        `owner`, so a dropped or reordered entry would hand one event's
        answer to another event's chain."""
        from sample_belief_reasoning import candidate_answers
        got = candidate_answers(["<think>10%</think>", "nothing numeric here",
                                 "<think>90%</think>"], "prob_marker")
        assert len(got) == 3
        assert got[0] == pytest.approx(0.10)
        assert got[1] is None
        assert got[2] == pytest.approx(0.90)


class TestStripStrayMarkers:
    """The stage-2 marker model sprays <|prob|> through its prose: a median of
    28 per chain on the 316396 canary, max 285, all 100 chains affected. The
    readout survives it because anchor_positions takes the LAST marker. An
    SFT target does not -- it teaches the spray forward."""

    def test_only_the_answer_span_marker_survives(self):
        from sample_belief_reasoning import strip_stray_markers
        got, n = strip_stray_markers(
            "<think>a <|prob|> b <|prob|> c</think>"
            "<probability><|prob|></probability>")
        assert got == ("<think>a  b  c</think>"
                       "<probability><|prob|></probability>")
        assert n == 2

    def test_the_surviving_marker_is_the_LAST_one(self):
        """Because that is the position the head reads. Keeping the first
        would move the read to the middle of the reasoning."""
        from sample_belief_reasoning import strip_stray_markers
        got, _ = strip_stray_markers("early <|prob|> late <|prob|>")
        assert got == "early  late <|prob|>"

    def test_a_clean_chain_is_untouched(self):
        from sample_belief_reasoning import strip_stray_markers
        text = "<think>reasoned</think><probability><|prob|></probability>"
        got, n = strip_stray_markers(text)
        assert got == text and n == 0

    def test_a_chain_with_no_marker_is_untouched(self):
        from sample_belief_reasoning import strip_stray_markers
        got, n = strip_stray_markers("<probability>0.4</probability>")
        assert got == "<probability>0.4</probability>" and n == 0

    def test_the_prose_is_otherwise_preserved_word_for_word(self):
        """The marker carries no information -- it is a pointer -- so removing
        it must not change a word of what the chain argues."""
        from sample_belief_reasoning import strip_stray_markers
        got, _ = strip_stray_markers(
            "I think the answer is around 60<|prob|>% here <|prob|>")
        assert "around 60% here" in got

    def test_exactly_one_marker_remains_however_many_there_were(self):
        from sample_belief_reasoning import strip_stray_markers
        got, n = strip_stray_markers("x <|prob|>" * 285)
        assert got.count("<|prob|>") == 1
        assert n == 284


class TestTheBaselineTargetCarriesNoMarker:
    """The baseline shares the extended tokenizer and never supervised the
    marker embedding, so at temperature 1.0 it leaks the token in digit
    position: 614 of 4,000 chains on job 316635, 1,181 markers, "maybe
    0.5<|prob|> or 0.58". Writing those as targets would train the CONTROL
    arm to emit the marker -- the one thing that separates the arms."""

    def test_every_marker_goes_when_there_is_no_span_to_protect(self):
        from sample_belief_reasoning import strip_stray_markers
        got, n = strip_stray_markers("maybe 0.5<|prob|> or 0.58<|prob|>",
                                     keep_last=False)
        assert got == "maybe 0.5 or 0.58"
        assert n == 2

    def test_a_lone_marker_is_removed_too(self):
        """keep_last=True returns a single marker untouched, which is right
        for the arm whose span holds one and wrong for the arm that has no
        span. This is the difference between the two modes."""
        from sample_belief_reasoning import strip_stray_markers
        assert strip_stray_markers("like 0.000<|prob|>.",
                                   keep_last=False) == ("like 0.000.", 1)
        assert strip_stray_markers("like 0.000<|prob|>.") == (
            "like 0.000<|prob|>.", 0)

    def test_a_digit_flanked_marker_joins_the_digits(self):
        """49 of the 1,181 sat between digits. Joining is what the model was
        reaching for -- the marker took a digit slot -- and the alternative,
        leaving it in, is the defect being fixed."""
        from sample_belief_reasoning import strip_stray_markers
        got, _ = strip_stray_markers("price is now 0.1<|prob|>0. But",
                                     keep_last=False)
        assert got == "price is now 0.10. But"

    def test_the_answer_survives_a_marker_inside_the_span(self):
        """3 of 4,000 baseline spans held one. parse_text strips markers
        itself, so the value is the same read before or after -- pinned
        because the ordering in main() relies on it."""
        from sample_belief_reasoning import candidate_answers, \
            strip_stray_markers
        raw = "<probability>0.1<|prob|>0</probability>"
        stripped, _ = strip_stray_markers(raw, keep_last=False)
        assert stripped == "<probability>0.10</probability>"
        assert candidate_answers([raw], "baseline") == \
            candidate_answers([stripped], "baseline")

    def test_a_clean_baseline_chain_is_untouched(self):
        from sample_belief_reasoning import strip_stray_markers
        text = "<think>reasoned</think><probability>0.42</probability>"
        assert strip_stray_markers(text, keep_last=False) == (text, 0)


class TestCleanTarget:
    """What actually gets written, per arm. The baseline branch exists
    because `<|prob_in|>` was found in 1,273 places in job 316635's targets
    AFTER that run had finished -- more often than `<|prob|>` itself."""

    def test_the_baseline_target_keeps_neither_marker(self):
        from sample_belief_reasoning import clean_target
        got, n, why = clean_target(
            "<think>maybe 0.5<|prob|> given <|prob_in|> 0.3</think>"
            "<probability>0.44</probability>", "baseline")
        assert "<|prob" not in got
        assert n == 2
        assert why == "baseline"

    def test_the_marker_target_keeps_exactly_the_span_marker(self):
        from sample_belief_reasoning import clean_target
        got, n, why = clean_target(
            "<think>a <|prob|> b <|prob_in|> c</think>"
            "<probability><|prob|></probability>", "prob_marker")
        assert got.count("<|prob|>") == 1
        assert "<|prob_in|>" not in got
        assert got.endswith("<probability><|prob|></probability>")
        assert n == 2 and why == "native"

    def test_a_span_holding_the_INPUT_marker_counts_as_substituted(self):
        """Forcing runs before the input-marker strip for this reason: if
        the strip went first the span would be empty and the run would
        report "appended", hiding that the model did emit a span."""
        from sample_belief_reasoning import clean_target
        got, _, why = clean_target(
            "<think>x</think><probability><|prob_in|></probability>",
            "prob_marker")
        assert why == "substituted"
        assert got.endswith("<probability><|prob|></probability>")

    def test_a_clean_chain_of_either_arm_is_untouched(self):
        from sample_belief_reasoning import clean_target
        base = "<think>r</think><probability>0.42</probability>"
        assert clean_target(base, "baseline") == (base, 0, "baseline")
        mark = "<think>r</think><probability><|prob|></probability>"
        assert clean_target(mark, "prob_marker") == (mark, 0, "native")


class TestTheBaselineHasNoNativeRate:
    """Job 317069 printed "marker emitted natively in 0 of 4,000 candidates
    (0.0%); the rest were forced: {'baseline': 4000}" -- three false
    statements in one line about the arm whose definition is having no
    marker channel."""

    def test_the_baseline_forces_nothing(self):
        from sample_belief_reasoning import arm_forces_a_marker
        assert not arm_forces_a_marker("baseline")

    def test_the_marker_arm_does(self):
        from sample_belief_reasoning import arm_forces_a_marker
        assert arm_forces_a_marker("prob_marker")
