"""Reading the native probability outside training.

Every loop, sigma and precision run so far used text only, because nothing
could read the marker at inference -- the training path hooks lm_head inside
VeRL's actor. This is the piece that makes a native arm possible, so the ways
it can silently become a text arm are what get tested.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from prob_token.heads import ScalarSigmoidHead  # noqa: E402
from prob_token.infer_readout import (  # noqa: E402
    NativeReadoutUnavailable,
    marker_id,
    read_probabilities,
)

HIDDEN = 16
MARKER = 7


class _Tok:
    """Just enough tokenizer: characters are tokens, '#' is the marker."""

    unk_token_id = 99

    def __init__(self, known=True):
        self.known = known

    def convert_tokens_to_ids(self, tokens):
        if not self.known:
            return [self.unk_token_id]
        return [MARKER]

    def __call__(self, texts, return_tensors=None, padding=None,
                 truncation=None, return_offsets_mapping=False,
                 add_special_tokens=True):
        """One char per token, with offsets.

        The fake now returns offset_mapping and accepts
        add_special_tokens, because a real fast tokenizer does both and
        read_probabilities needs them to tell the prompt from the
        completion. A fake narrower than the thing it stands for is how a
        caller passes an argument no test exercises.
        """
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        rows = [[MARKER if ch == "#" else (ord(ch) % 50) + 10 for ch in t]
                for t in batch]
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), 0, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        if single:
            return {"input_ids": ids[0].tolist(),
                    "attention_mask": mask[0].tolist()}
        out = {"input_ids": ids, "attention_mask": mask}
        if return_offsets_mapping:
            offs = torch.zeros((len(rows), width, 2), dtype=torch.long)
            for i, r in enumerate(rows):
                for j in range(len(r)):
                    offs[i, j, 0] = j
                    offs[i, j, 1] = j + 1
            out["offset_mapping"] = offs
        return out


class _Model(torch.nn.Module):
    """Returns a hidden state that encodes each position, so a misread is
    detectable rather than plausible."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(1, HIDDEN)

    def forward(self, input_ids=None, attention_mask=None,
                output_hidden_states=False):
        b, s = input_ids.shape
        base = torch.arange(s, dtype=torch.float32).reshape(1, s, 1)
        hidden = self.lin(base.expand(b, s, 1))
        return type("R", (), {"hidden_states": (hidden,)})()


def _head():
    """A head that actually RESPONDS to its input.

    A head at initialisation returns nearly the same probability for every
    hidden state, so a test cannot tell a correct read from a misread -- my
    first version of this fixture produced 0.5 for every position and two
    position tests passed vacuously in the wrong direction. Randomising the
    weights is what makes "the marker's position was used" a checkable claim.

    The fixture was FactorizedDigitHead until the non-sigmoid heads were
    removed; what these tests check is WHERE the read happens, not which
    head does it.
    """
    torch.manual_seed(0)
    head = ScalarSigmoidHead(HIDDEN).eval()
    with torch.no_grad():
        for param in head.parameters():
            param.normal_(0.0, 0.5)
    return head


def test_a_tokenizer_that_does_not_know_the_marker_refuses():
    """The failure that would make a marker arm score as a text arm: a merged
    checkpoint missing its added_tokens."""
    with pytest.raises(NativeReadoutUnavailable, match="not a single token"):
        marker_id(_Tok(known=False))
    assert marker_id(_Tok()) == MARKER


def test_a_completion_with_no_marker_reads_none_not_a_number():
    """An absent marker is a FORMAT failure. Returning a probability would
    score a fallback row as a forecast, which is what cost job 260281."""
    got = read_probabilities(_Model(), _Tok(), ["ab"], ["cd"], MARKER, _head())
    assert got == [None]


def test_the_probability_is_read_at_the_marker_position():
    """The hidden state here encodes the position, so reading the wrong one
    gives a different number -- the point of the fixture.

    Both markers are now in the COMPLETION. This test used to put one in the
    prompt ("a#" + "bcd") and assert a probability came back, which is the
    bug: the treatment prompt instructs "Emit the single token <|prob|>
    there", so a prompt marker is an instruction and not a forecast.
    """
    model, tok, head = _Model(), _Tok(), _head()
    early = read_probabilities(model, tok, ["a"], ["#bcd"], MARKER, head)[0]
    late = read_probabilities(model, tok, ["a"], ["bcd#"], MARKER, head)[0]
    assert early is not None and late is not None
    assert early != late, "position is being ignored"


def test_the_last_marker_wins_matching_the_text_side():
    """The prompt demands the answer END with the probability, and the text
    parser takes the last span. Both channels must be read under the same
    rule or they are not comparable."""
    model, tok, head = _Model(), _Tok(), _head()
    last = read_probabilities(model, tok, ["a"], ["#bc#"], MARKER, head,
                              which="last")[0]
    first = read_probabilities(model, tok, ["a"], ["#bc#"], MARKER, head,
                               which="first")[0]
    assert last != first
    # default must be "last"
    assert read_probabilities(model, tok, ["a"], ["#bc#"], MARKER,
                              head)[0] == last


def test_padding_is_never_read():
    """A right-padded batch would hand the head a pad position's hidden state.
    Batching two sequences of different length must give each the same answer
    it gets alone."""
    model, tok, head = _Model(), _Tok(), _head()
    alone_short = read_probabilities(model, tok, ["a#"], [""], MARKER, head)[0]
    alone_long = read_probabilities(model, tok, ["abcdef#"], [""], MARKER,
                                    head)[0]
    together = read_probabilities(model, tok, ["a#", "abcdef#"], ["", ""],
                                  MARKER, head, batch_size=2)
    assert together[0] == pytest.approx(alone_short)
    assert together[1] == pytest.approx(alone_long)


def test_batching_does_not_change_any_answer():
    model, tok, head = _Model(), _Tok(), _head()
    prompts = ["a#", "ab#", "abc#", "abcd#", "x#"]
    one = read_probabilities(model, tok, prompts, [""] * 5, MARKER, head,
                             batch_size=1)
    many = read_probabilities(model, tok, prompts, [""] * 5, MARKER, head,
                              batch_size=4)
    assert one == pytest.approx(many)


def test_the_read_is_deterministic():
    """Sampling the readout cost 0.0165 of Brier in training, four times the
    noise floor. A sampled read must not be reachable through this function."""
    model, tok, head = _Model(), _Tok(), _head()
    a = read_probabilities(model, tok, ["ab#"], [""], MARKER, head)[0]
    b = read_probabilities(model, tok, ["ab#"], [""], MARKER, head)[0]
    assert a == b
    import inspect
    src = inspect.getsource(read_probabilities)
    assert "sample=False" in src


def test_every_probability_is_in_range():
    model, tok, head = _Model(), _Tok(), _head()
    # markers in the completion, which is the only place a forecast lives
    for p in read_probabilities(model, tok, ["a", "bcd", "e"], ["#"] * 3,
                                MARKER, head):
        assert p is not None and 0.0 <= p <= 1.0


def test_a_head_file_without_a_spec_says_what_to_do():
    """prepare_arm_checkpoints wrote weights only in checkpoints produced
    before 2026-10-16, and load_head rebuilds from spec["variant"] and
    spec["hidden_size"] -- so both marker arms died with KeyError("spec") in
    the eval gate AFTER a successful SFT. Guessing the architecture from
    tensor shapes would be worse than refusing; the message names the fix."""
    import tempfile
    from prob_token.infer_readout import load_head

    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "prob_head.pt"
        torch.save({"head": {}}, path)
        with pytest.raises(NativeReadoutUnavailable, match="carries no 'spec'"):
            load_head(path)


def test_every_load_head_call_site_unpacks_the_spec():
    """A source test, because the unit test above passes while a consumer is
    broken.

    load_head returns (head, spec). test_a_bucket_head_round_trips_through_
    load_head unpacks it correctly and went green while
    check_warmstart_format.py did ``head = load_head(path)`` and then
    ``head.to("cuda")``. Job 277106 died on that line AFTER paying for
    generation -- the failure is cheap to prevent and expensive to discover,
    because it needs a GPU, a 16 GB load and 200 rollouts to reach.

    The spec is not decoration: it is the provenance that makes a rebuilt head
    checkable against the checkpoint it came from, and a call site that drops
    it has also dropped that check.
    """
    import ast

    root = pathlib.Path(__file__).resolve().parents[1]
    offenders = []
    for path in list(root.glob("scripts/*.py")) + list(
            root.glob("src/**/*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            call = node.value
            if not (isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "load_head"):
                continue
            target = node.targets[0]
            if not (isinstance(target, ast.Tuple) and len(target.elts) == 2):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not offenders, (
        "load_head returns (head, spec); these call sites take one value: "
        + ", ".join(offenders)
    )


def test_every_reader_of_the_head_uses_the_same_position():
    """Two conventions for one quantity, and the mismatch was silent.

    The head is fitted on h_{t-1}, the state that PREDICTS the marker --
    fit_prob_head says so and the RL path enforces it through
    anchor_positions. infer_readout read h_t, the state whose INPUT is the
    marker and whose job is to predict </probability>. A head trained for RL
    and read at inference was handed a vector it had never seen, and nothing
    could notice: both are valid hidden states and the head returns a
    probability either way.

    So the position is now readout_positions() at every site that reads a
    head, asserted here because a plain integer index reintroduces the bug
    without changing any test's behaviour.
    """
    import ast

    root = pathlib.Path(__file__).resolve().parents[1]
    readers = ["src/prob_token/infer_readout.py",
               "scripts/fit_prob_head.py"]
    for rel in readers:
        src = (root / rel).read_text()
        shifted = ("readout_positions(" in src
                   # fit_prob_head predates the helper and writes the shift
                   # out, which is the same convention stated literally
                   or "t - 1]" in src)
        assert shifted, f"{rel} reads the head without the t-1 shift"
        tree = ast.parse(src)
        # and no site may index a hidden state at a bare marker hit
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            text = ast.unparse(node)
            if "hidden[" in text and "hits[-1]" in text:
                assert "readout_positions" in text, f"{rel}: {text}"


def test_the_readout_does_not_materialise_every_layer():
    """37 layers kept when the head reads one.

    Job 277642 OOM'd allocating 3.80 GiB on an 80 GB card: a 4k prompt plus a
    1,100-token reasoning chain is ~5k positions, and the belief task's ~40
    had hidden the cost entirely. last_hidden_state is the same tensor, since
    the final norm is applied before hidden_states collects it.
    """
    src = (pathlib.Path(__file__).resolve().parents[1] / "src" / "prob_token"
           / "infer_readout.py").read_text()
    assert "last_hidden_state" in src
    i = src.index("def read_probabilities")
    body = src[i:]
    # the all-layers path may survive only as a named fallback
    assert body.count("output_hidden_states=True") <= 1, (
        "the readout should prefer the base model's last_hidden_state"
    )


def test_a_marker_in_the_prompt_is_never_read_as_the_answer():
    """The treatment prompt SAYS "Emit the single token <|prob|> there".

    So every prompt contains a marker, and taking the last marker of
    prompt+completion returns the instruction's hidden state whenever the
    completion emitted none. Job 277913 reported "300/300 markers read" while
    its own usage gate measured 39.7% of completions carrying no probability:
    roughly 119 probabilities read off a sentence that is not a forecast, and
    a number for every row makes the failure invisible.
    """
    import torch
    from prob_token.infer_readout import read_probabilities

    class _Tok:
        """Char-per-token, so offsets are exact and checkable."""

        def __call__(self, texts, return_tensors=None, padding=None,
                     truncation=None, return_offsets_mapping=False):
            width = max(len(t) for t in texts)
            ids, mask, offs = [], [], []
            for t in texts:
                row = [ord(c) for c in t] + [0] * (width - len(t))
                ids.append(row)
                mask.append([1] * len(t) + [0] * (width - len(t)))
                offs.append([(i, i + 1) for i in range(len(t))]
                            + [(0, 0)] * (width - len(t)))
            out = {"input_ids": torch.tensor(ids),
                   "attention_mask": torch.tensor(mask)}
            if return_offsets_mapping:
                out["offset_mapping"] = torch.tensor(offs)

            class _Enc(dict):
                def pop(self, k, d=None):
                    return dict.pop(self, k, d)
            return _Enc(out)

    class _Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # read_probabilities takes its dtype from the head's parameters
            self.unused = torch.nn.Parameter(torch.zeros(1))

        def forward(self, h, sample=False):
            # the probability encodes WHICH position was read
            value = float(h.reshape(-1)[0].item()) / 1000.0
            return type("R", (), {"probability": torch.tensor([value])})()

    class _Base(torch.nn.Module):
        def forward(self, input_ids=None, attention_mask=None):
            pos = torch.arange(input_ids.shape[1], dtype=torch.float32)
            hidden = pos.reshape(1, -1, 1).expand(input_ids.shape[0], -1, 4)
            return type("R", (), {"last_hidden_state": hidden.contiguous()})()

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Base()
            self.p = torch.nn.Parameter(torch.zeros(1))

    marker = ord("M")
    # prompt carries a marker at index 1; the completion carries none
    got = read_probabilities(_Model(), _Tok(), ["aMb"], ["xyz"], marker,
                             _Head(), batch_size=1)
    assert got == [None], f"read the prompt's marker: {got}"

    # and when the completion DOES carry one, that is the position read
    got = read_probabilities(_Model(), _Tok(), ["aMb"], ["xM"], marker,
                             _Head(), batch_size=1)
    # completion marker is at index 4 of "aMbxM", read at t-1 = 3
    assert got == [pytest.approx(0.003)], got


def test_nothing_the_position_mask_touches_is_left_off_the_device():
    """A CPU/CUDA mismatch that no CPU-only test can reproduce.

    offset_mapping was popped from the batch BEFORE the move to the device, so
    the completion mask ANDed a CPU tensor with a CUDA attention mask and job
    278068 died on "found at least two devices". Every tensor the mask reads
    must therefore be moved in the SAME statement that moves the batch, which
    is a structural property and checkable in the source even where the fault
    is not reproducible here.
    """
    src = (pathlib.Path(__file__).resolve().parents[1] / "src" / "prob_token"
           / "infer_readout.py").read_text()
    i = src.index("def read_probabilities")
    body = src[i:]
    move = body.index("for k, v in enc.items()")
    pop = body.index('enc.pop("offset_mapping"')
    assert pop > move, (
        "offset_mapping must leave the batch AFTER the device move, or it "
        "stays on the CPU"
    )
    # and it must not be fetched destructively before the move
    assert 'enc.pop("offset_mapping", None)\n        except TypeError' not in body


def test_forcing_the_span_is_idempotent_and_reports_what_it_did():
    """The marker is a pointer, not a number.

    The forecast is in the hidden state either way, and anchor_positions
    already anchors every sequence "marker or not" because the probability is
    always read from the state and never from text -- so the RL path never
    needed the token emitted and only the eval path did. Forcing removes that
    inconsistency and puts the read back on the distribution the head was
    fitted on.

    What it must not do is hide the natural emission rate, which is why every
    call returns a reason.
    """
    from prob_token.infer_readout import force_marker_span

    already = "<probability><|prob|></probability>"
    out, why = force_marker_span(already)
    assert (out, why) == (already, "native")
    # idempotent: forcing a forced text changes nothing further
    assert force_marker_span(out) == (already, "native")

    # the twin, which is the measured 42% failure
    out, why = force_marker_span("r\n<probability><|prob_in|></probability>")
    assert why == "substituted" and out.endswith(already)
    # a decimal, which is the text channel leaking into the marker arm
    out, why = force_marker_span("r\n<probability>0.42</probability>")
    assert why == "substituted" and out.endswith(already)
    # no span at all
    out, why = force_marker_span("just reasoning")
    assert why == "appended" and out.endswith(already)
    assert out.startswith("just reasoning")

    # the LAST span is the one rewritten, matching the parser's convention
    two = ("<probability><|prob_in|></probability> mid "
           "<probability><|prob_in|></probability>")
    out, _ = force_marker_span(two)
    assert out.count("<|prob|>") == 1 and out.endswith(already)
    assert "<|prob_in|>" in out, "only the last span should be rewritten"


