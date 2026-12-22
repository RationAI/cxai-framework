"""The writer sees indexed selected pairs. Only H sees the model output."""

import pytest
from cxai.agents import Rule, explain, read, report, select, write


def test_selection_keeps_only_scores_strictly_above_threshold():
    assert select([0, 0.4, 0.8, 0.4]) == {1, 2, 3}
    assert select([0.8, 0.9, 0.8], 0.8) == {1}
    assert select([1, 0.9, 1], 1) == frozenset()
    assert select([0, 0]) == frozenset()


def test_no_information_from_omitted_terms_or_scores():
    rule = Rule(("Score",), 0.5)
    calls = []

    def record(prompt, inputs):
        calls.append(inputs)
        return "reply"

    def reader(i):
        assert i in (0, 2)
        return read(f"Part {i}", 0.5, "left", record)

    def run(omitted):
        return explain(
            rule,
            [0.6, 0.1, 1],
            [(2.0,), (omitted,), (-1.0,)],
            reader,
            threshold=0.5,
        )

    trace = run(37.0)
    assert trace == run(-41.0)
    assert calls[:2] == calls[2:]
    assert trace["selected"] == [0, 2]
    assert all("Score" not in str(c) for c in calls[:2])
    assert [r["value"] for r in trace["writer"]["rows"]] == ["Score +2", "Score -1"]
    assert len(calls) == 4
    assert (
        "“Part 2”" in trace["writer"]["text"] and "“Part 0”" in trace["writer"]["text"]
    )


def test_minimum_selects_all_ties():
    rule = Rule(("Truth",), None)
    trace = explain(
        rule,
        [0.0, 1.0, 1.0],
        [(0.9,), (0.45,), (0.45,)],
        lambda i: read(str(i), 0.3, "left"),
    )
    assert trace["selected"] == [1, 2]
    assert trace["writer"]["text"].count("limits the score") == 2
    assert "lowest" in report(rule, (0.45,), [(0.45,)], (0,))["rule"]


def test_vector_terms():
    terms = {1: ("B", (2.0, 2.0)), 0: ("A", (1.0, -1.0))}
    out = write(Rule(("Cup", "Pot")), terms)
    assert out["rows"][0] == dict(description="A", value="Cup +1 · Pot -1")
    assert "raises the Cup score by 1 and lowers the Pot score by 1" in out["text"]


def test_writer_joins_without_changing_protected_content():
    terms = {
        0: ("the concept “Tea” is most relevant here", (2.0,)),
        1: ("the concept “Pot” is most relevant there", (-1.0,)),
    }
    out = write(Rule(("Score",)), terms)
    assert "“Tea”" in out["text"] and "“Pot”" in out["text"]
    assert "raises the score by 2" in out["text"]
    assert "lowers the score by 1, partly offsetting this increase" in out["text"]
    assert out == write(Rule(("Score",)), terms)


def test_report_distinguishes_omissions_from_recovery():
    values = [(2.0,), (3.0,), (-3.0,)]
    rule = Rule(("Score",), 0.5)
    filtered = report(rule, (7.0,), values, [0])
    assert filtered["recovered"] == "Score 2.500"
    assert "contribute 0 in total" in filtered["text"]
    assert "starting score is 0.500" in filtered["text"]
    assert "other concepts" not in report(rule, (7.0,), values, [0, 1, 2])["text"]
    assert (
        "omits" in report(Rule(("Truth",), None), (0.5,), [(0.5,), (0.5,)], [0])["text"]
    )
    with pytest.raises(ValueError, match="distinct"):
        report(rule, (7.0,), values, [0, 0])


def test_empty_selection_makes_no_calls():
    def fail(*args):
        pytest.fail("Unexpected call")

    result = explain(Rule(("Score",)), [0.0], [(1.0,)], fail)
    assert result["selected"] == result["readers"] == result["writer"]["rows"] == []


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_bad_relevance_rejected(bad):
    with pytest.raises(ValueError):
        select([bad])


def test_invalid_attribution_shape():
    with pytest.raises(ValueError):
        write(Rule(("A", "B")), {0: ("missing", (1.0,))})


def test_minimum_writer_requires_minimizer_selection():
    with pytest.raises(ValueError, match="minimizers"):
        explain(
            Rule(("Truth",), None),
            [1.0, 0.0],
            [(0.4,), (0.4,)],
            lambda i: pytest.fail("unexpected reader"),
        )


def test_group_order_stable_sign_magnitude_and_zeros():
    pairs = (
        ("A", (-1.0,)),
        ("B", (2.0,)),
        ("C", (0.0,)),
        ("D", (-3.0,)),
        ("E", (2.0,)),
    )
    indexed = dict(enumerate(pairs))
    writer = write(Rule(("Score",)), indexed)
    assert writer == write(Rule(("Score",)), dict(reversed(indexed.items())))
    assert [r["description"] for r in writer["rows"]] == list("ABCDE")
    assert [s.split()[0] for s in writer["text"].split(". ")] == list("DABEC")
    assert (
        "cancelling this increase"
        in write(Rule(("Score",)), {1: ("B", (-2.0,)), 0: ("A", (2.0,))})["text"]
    )


def test_catalogue_ties_and_localized_references():
    from cxai.agents import Reference, name_concept

    refs = [Reference(i, float(i % 2), f"img{i}", (i,)) for i in reversed(range(6))]
    calls = []

    def namer(prompt, high, low):
        calls.append((prompt, high, low))
        return "round"

    record = name_concept(refs, namer, size=2, mode="relevance")
    assert record.source == "relevance" and record.name == "round"
    assert [r.index for r in record.high] == [1, 3]
    assert [r.index for r in record.low] == [2, 4]
    uniform = name_concept(refs[::2], namer, size=1)
    assert uniform.name == "unclear" and len(calls) == 1


def test_location_unclear():
    assert (
        "no distinct relevance peak"
        in read("wing", 0.5, "left", lambda *_: "unclear")["description"]
    )


def test_catalogue_keeps_supplied_names_and_infers_only_missing_ones():
    from cxai.agents import Reference, catalogue

    refs = [Reference(i, i / 3, str(i), (i,)) for i in range(4)]
    calls = []

    def namer(prompt, high, low):
        calls.append((prompt, high, low))
        return "bar"

    names = catalogue(["wheel", refs], namer, size=2)
    assert [n.name for n in names] == ["wheel", "bar"]
    assert names[0].source == "supplied" and names[1].source == "presence"
    assert len(calls) == 1 and calls[0][1] == names[1].high


def test_interpret_is_text_only():
    from cxai.agents import interpret

    captured = []

    def language(prompt, inputs):
        captured.append((prompt, inputs))
        assert all(isinstance(s, str) for s in inputs)
        return "stripes along the zebra’s back"

    result = interpret(
        "Stripes", 0.9, "a zebra and a crossing", 0.8, "a striped back", language
    )
    assert captured == [(result["question"], tuple(result["inputs"]))]
    assert len(result["inputs"]) == 5
    assert "stripes along the zebra’s back" in result["description"]
    assert "Stripes" in result["description"]
    assert "attribution" not in str(captured).lower()


def test_interpret_does_not_infer_the_effect_of_absence():
    from cxai.agents import interpret

    result = interpret("Helmet", 0, "bare head", 0.85, "a head", lambda *_: "unclear")
    assert "reported absence" in result["description"]
    assert "no clear match" in result["description"]
    assert "lowers" not in result["description"]


def test_token_observations_remain_separate_until_reading():
    from cxai.agents import observe_and_read

    calls = []

    def language(prompt, evidence):
        calls.append(evidence)
        return ("a cup of tea", "the cup", "tea in a cup")[len(calls) - 1]

    trace = observe_and_read(
        "Beverage",
        0.9,
        0.6,
        ["tea", "in", "a", "cup"],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        vision=lambda *_: pytest.fail("A text input should not require vision"),
        language=language,
    )
    assert calls[:2] == [
        ("Peak words in brackets: [tea] in a cup",),
        ("Peak words in brackets: tea in a [cup]",),
    ]
    assert calls[2][0] == "Name: Beverage"
    assert trace["concept_view"]["observation"] == "a cup of tea"
    assert trace["relevance_view"]["observation"] == "the cup"
    assert trace["reply"] == "tea in a cup"


def test_relevance_ranking_does_not_decide_the_narrative():
    def run(relevance):
        return explain(
            Rule(("Score",)),
            relevance,
            [(1.0,), (-3.0,), (2.0,)],
            lambda i: {"description": f"Part {i}"},
        )

    left = run([1.0, 0.1, 0.5])
    right = run([0.1, 0.5, 1.0])
    assert left["writer"] == right["writer"]
    text = left["writer"]["text"]
    assert text.index("Part 1") < text.index("Part 2") < text.index("Part 0")


def test_blind_description_and_numeric_effect_are_separate():
    from cxai.agents import describe

    pair = describe(
        "Blue triangle",
        1,
        "top right and bottom left",
        "where two blue triangles appear.",
    )
    diamond = describe(
        "Orange diamond", 1, "bottom right", "where an orange diamond appears"
    )
    out = write(
        Rule(("Yes logit",)),
        {
            0: (pair["description"], (1.592,)),
            1: (diamond["description"], (0.332,)),
        },
    )
    assert out["text"] == (
        "The concept “Blue triangle” is most relevant at the top right and bottom left, "
        "where two blue triangles appear. It raises the Yes score by 1.592. "
        "The concept “Orange diamond” is most relevant at the bottom right and raises the Yes score by 0.332."
    )


@pytest.mark.parametrize(
    "reply",
    [
        "unclear",
        "a red patch",
        "where red appears, where blue appears",
        "where a score appears. It adds 9.",
    ],
)
def test_malformed_observation_is_kept_only_in_evidence(reply):
    from cxai.agents import describe

    result = describe("Stripes", 1, "right", reply)
    assert (
        result["description"] == "The concept “Stripes” is most relevant on the right"
    )
    assert reply in result["inputs"][-1]


def test_blind_text_observation_must_end_at_the_highlight():
    from cxai.agents import observe_and_describe

    for reply in ("tea into", "the cup", "where a noun appears"):
        reader = observe_and_describe(
            "Direction",
            1,
            ["tea", "into", "the"],
            [0, 0, 1],
            vision=None,
            language=lambda *_: reply,
        )
        assert reader["relevance_view"]["reply"] == reply
        assert reader["relevance_view"]["observation"] == "unclear"
        assert "where" not in reader["description"]
