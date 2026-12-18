"""The shared agent takes no dataset, model, method or prompt selector."""

import pytest

from cxai.agent import READ, WRITE, ConceptEvidence, Evidence, explain


def test_independent_readers_and_single_writer():
    evidence = Evidence(
        (ConceptEvidence("A", (1.0, -0.5), "left"), ConceptEvidence("B", (-0.25, 0.0))),
        ("X", "Y"),
        reference=0.5,
        decision="highest",
    )
    calls = []

    def agent(question, inputs):
        calls.append((question, inputs))
        return f"reply {len(calls)}"

    trace = explain(evidence, agent)
    assert [prompt for prompt, _ in calls] == [READ, READ, WRITE]
    assert calls[0][1] == ("Concept: A.", "left", "Contribution: X +1.000, Y -0.500.")
    assert calls[1][1] == (
        "Concept: B.",
        "Location: not supplied.",
        "Contribution: X -0.250, Y +0.000.",
    )
    assert calls[2][1] == (
        evidence.rule(),
        "reply 1",
        "reply 2",
        "Explanation result: X +1.250, Y +0.000.",
    )
    assert trace["totals"] == [1.25, 0.0]
    assert trace["writer"]["raw"] == "reply 3"


def test_minimum_and_single_term_use_identical_instructions():
    minimum = Evidence(
        (ConceptEvidence("A", (0.65,)), ConceptEvidence("B", (0.47,))),
        ("truth",),
        reference=None,
    )
    single = Evidence(
        (ConceptEvidence("C", (0.47,)),),
        ("Yes logit",),
        decision="sign",
        signs=("Yes", "No"),
    )
    for source in (minimum, single):
        trace = explain(source, lambda q, _: q)
        assert trace["totals"] == [0.47]
        assert all(r["raw"] == READ for r in trace["readers"])
        assert trace["writer"]["raw"] == WRITE


def test_empty_evidence_skips_language_calls():
    assert (
        explain(Evidence((), ("score",)), lambda *_: pytest.fail("Unexpected call"))
        is None
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(targets=("a", "b")),
        dict(targets=("a",), reference=float("nan")),
        dict(targets=("a",), decision="sign"),
        dict(targets=("a",), decision="prompt-b"),
    ],
)
def test_bad_input_rejected_before_inference(kwargs):
    with pytest.raises(ValueError):
        Evidence((ConceptEvidence("A", (0.5,)),), **kwargs)
