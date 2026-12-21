"""Check the evidence boundaries of the text pipeline against a real realization."""

import pytest

from cxai_demos.datasets import text
from cxai_demos.end_user import NAME, READ, explain, name_concept, read
from cxai_demos.text_instances import extend_text_cbllm, text_cbllm


def test_reference_contrast_and_no_contrast():
    calls = []

    def namer(prompt, evidence):
        calls.append((prompt, evidence))
        return "drink"

    refs = (("waited",), ("poured", "tea"), ("water",))
    name = name_concept(
        lambda x: len(x) / 2, lambda x: [0.5] * len(x), refs, namer, m=1
    )
    assert name == "drink"
    prompt, (low, high, peaks) = calls.pop()
    assert prompt == NAME and "water" in low and "tea" in high
    assert name_concept(lambda x: 0.5, None, refs, namer, m=1) == "unclear"
    assert not calls


@pytest.mark.parametrize("threshold,count", [(0, 2), (0.75, 1), (1, 0)])
def test_selection_restricts_descriptions_and_attributions(threshold, count):
    method = extend_text_cbllm(text_cbllm("cup"))
    tokens = text.dataset()["into"]
    calls = []

    def agent(prompt, evidence):
        calls.append((prompt, evidence))
        return "description" if prompt == READ else "explanation"

    result = explain(
        method,
        tokens,
        text.CONCEPTS,
        target="cup",
        threshold=threshold,
        reader=agent,
    )
    expected = [READ] * count
    assert [prompt for prompt, _ in calls] == expected
    assert "explanation gives 3, but the model gives 4" in result
    assert float(method.predict(tokens)) == 4.0
    if count:
        assert "“Beverage”" in result
        assert "cup" not in str(calls[-1][1])
        assert "raises the score by 2" in result
    assert ("raises the score by 1" in result) == (count == 2)
    assert ("contribute +1 in total" in result) == (count == 1)
    for _, evidence in calls[:count]:
        assert "3:tea" in evidence[1]
        assert "contribution" not in str(evidence) and "cup" not in str(evidence)
    if count == 1:
        assert "Beverage" in calls[0][1][0]
        assert "'tea' (3)" in calls[0][1][1]


def test_uniform_token_relevance():
    assert "no location stands out" in read("test", 0, (("a", "b"), [0, 0]))
