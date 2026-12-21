"""Language calls see selected concept evidence and previous responses only."""

import json
from pathlib import Path
from sys import float_info

import pytest
import torch
from cxai_demos.datasets import vehicles
from cxai_demos.vehicle_instances import extend_vehicle_ice, vehicle_ice

from cxai.agents import verbalize
from cxai.agents.verbalization import compose, coverage_traces, evidence, select_concepts


def test_vehicle_readers_need_no_prediction_or_recovered_score(monkeypatch):
    method = extend_vehicle_ice(vehicle_ice(0))

    def unexpected(*args):
        raise AssertionError("prediction or recovery should not be requested")

    for attr in (
        "predict",
        "induced_predict",
        "recover_from_attributions",
        "reconstruct",
    ):
        monkeypatch.setattr(type(method), attr, unexpected)
    trace = verbalize(
        method,
        vehicles.dataset()["x3"],
        names=vehicles.CONCEPTS,
        target="Bicycle",
    )
    assert trace["focus"] == dict(
        measure="Relative magnitude", concepts=[0], retained=1, bound=0, error=0
    )
    assert len(trace["stages"]) == 1
    assert (
        "Wheels" in trace["summary"]
        and trace["source"]["groups"]["Attribution"][0]["value"] == 3
    )
    assert "bottom left and bottom right" in trace["summary"]
    assert "Pedals" not in trace["summary"]
    assert "Rule" in trace["source"]["rule"]


def test_reader_isolation_and_writer_receives_raw_responses():
    report = dict(c=[1.0, 0.1, 0.7], r=[0.0, 0.6, 0.9], phi=[99.0, -2.0, 1.0])
    source = evidence(report, ["A", "B", "C"], "test")
    assert (
        evidence(
            dict(report, f=56789, f_A=-54321, recovered=41701, z=object(), C=object()),
            ["A", "B", "C"],
            "test",
        )
        == source
    )
    calls = []
    replies = [
        " output C.\n",
        " response B.\n",
    ]

    def agent(question, inputs):
        calls.append(inputs)
        return replies[len(calls) - 1]

    trace = compose(source, agent)
    assert trace["focus"]["concepts"] == [2, 1]
    assert calls == [("Concept: C.",), ("Concept: B.",)]
    assert [s["raw"] for s in trace["stages"]] == replies[:2]
    assert [s["raw"] for s in trace["synthesis"]] == replies
    assert all(s["question"] is None for s in trace["synthesis"])
    assert [s["title"] for s in trace["synthesis"]] == [
        "Positive contribution",
        "Negative contribution",
    ]


def test_numeric_writer_only_receives_its_readers():
    report = dict(phi=[1337.0, 23.0], recovered=1360.0, f_A=1360.0, f=1200.0)
    source = evidence(report, ["Left", "Right"], "unseen class", additive_bias=0)
    calls = []

    def agent(question, inputs):
        calls.append(inputs)
        return f"response {len(calls)}"

    trace = compose(source, agent, coverage=1)
    assert calls == [
        ("Left raises the score by 1337.",),
        ("Right raises the score by 23.",),
        ("response 1", "response 2"),
    ]
    assert len(trace["synthesis"]) == 1
    assert trace["balance"]["total"] == 1360
    assert "1360" in trace["summary"]
    assert "Left (+1337)" in trace["summary"] and "Right (+23)" in trace["summary"]


@pytest.mark.parametrize("filename", ["recordings.json", "recordings-mcd.json"])
def test_recorded_runs_match_reader_and_writer_inputs(filename):
    path = Path(__file__).resolve().parents[1] / "examples/web" / filename
    runs = json.loads(path.read_text())
    assert {
        "x3/Bicycle/presence",
        "x3/Motorcycle/attribution",
        "k4/Red triangle/presence",
    } <= runs.keys()
    if filename == "recordings.json":
        assert "china/palace/provided" in runs
    else:
        focus = runs["x3/Bicycle/provided"]["traces"][-1]["focus"]
        assert focus["concepts"] == [0, 3]
        assert focus["error"] == 0
    for run in runs.values():
        assert set(run["source"]) == {"names", "target", "groups", "rule"}
        replies = iter(
            s["raw"]
            for trace in run["traces"]
            for s in trace["stages"] + trace["synthesis"]
            if s["question"]
        )
        assert coverage_traces(run["source"], lambda *_: next(replies)) == run["traces"]
        for pct in range(1, 101):
            chosen = next(
                t
                for t in run["traces"]
                if t["focus"]["bound"] == 0
                or (
                    pct < 100
                    and t["focus"]["retained"]
                    >= pct / 100 * (1 - 2 * float_info.epsilon)
                )
            )
            assert select_concepts(run["source"], pct / 100) == chosen["focus"]


def test_positions_and_absent_components():
    source = evidence(
        dict(f=0, concept_maps=torch.tensor([[0.0], [1.0]])),
        ["Concept"],
        "A",
        positions=["First", "Second"],
    )
    assert "Second" in compose(source)["summary"]
    assert "Attribution" not in source["groups"]
    for row in [dict(f=[0.2, 0.8]), dict(r=[0.0], c=[1.0])]:
        assert not compose(evidence(row, ["A"], "class"), lambda *_: 1 / 0)["stages"]


def test_signed_fallback_preserves_opposition():
    source = evidence(dict(phi=[1.0, -5.0, 0.0]), ["X", "Y", "Z"], "T")
    assert compose(source)["focus"] == dict(measure="Attribution", concepts=[1, 0])
    assert compose(source)["synthesis"][0]["title"] == "Negative contribution"


def test_relative_selection_bounds_the_change_and_preserves_method_relevance():
    a = [3.0, 1.0, -0.15, 0.05]
    source = evidence(
        dict(phi=a, r=[0.0, 0.0, 1.0, 1.0]), list("ABCD"), "test", additive_bias=17
    )
    assert source["groups"]["Relevance"][2]["value"] == 1
    assert source["groups"]["Relative magnitude"][0]["value"] == pytest.approx(3 / 4.2)
    result = compose(source)
    assert result["focus"]["concepts"] == [0, 1]
    assert result["balance"]["selected"] == 21
    assert result["balance"]["total"] == pytest.approx(20.9)
    assert result["balance"]["omitted"] == pytest.approx(-0.1)
    assert result["focus"]["error"] == pytest.approx(0.10)
    assert result["focus"]["bound"] == pytest.approx(0.20)
    assert [s["concept"] for s in result["stages"]] == [0, 1]
    assert select_concepts(source, 0.99)["concepts"] == [0, 1, 2, 3]
    assert select_concepts(source, 0.70)["concepts"] == [0]


def test_cancellation_tie_and_zero_mass():
    source = evidence(
        dict(phi=[1.0, -1.0, 2.0, 0.0]), list("ABCD"), "test", additive_bias=1
    )
    focus = select_concepts(source, 0.5)
    assert focus["concepts"] == [2]
    assert focus["bound"] == 2 and focus["error"] == 0
    assert select_concepts(source, 0.75)["concepts"] == [2, 0]
    assert select_concepts(source, 1)["concepts"] == [2, 0, 1]
    zero = evidence(dict(phi=[0.0, 0.0]), ["A", "B"], "test", additive_bias=10)
    assert compose(zero, lambda *_: 1 / 0)["focus"] == dict(
        measure="Relative magnitude", concepts=[], retained=None, bound=0, error=0
    )
    rounded = evidence(
        dict(phi=[1.0, 0.0, 2.999999999999999]), list("ABC"), "test", additive_bias=0
    )
    assert select_concepts(rounded, 0.75)["concepts"] == [2]
    assert select_concepts(rounded, 0.750001)["concepts"] == [2, 0]
    tiny = evidence(dict(phi=[1.0, 1e-22]), ["A", "B"], "test", additive_bias=0)
    assert select_concepts(tiny, 1)["concepts"] == [0, 1]


@pytest.mark.parametrize("coverage", [0, -1, 1.1, float("nan"), True])
def test_bad_coverage(coverage):
    with pytest.raises(ValueError):
        select_concepts({}, coverage)


def test_minimum_recovery_never_offers_additive_guarantee():
    from cxai_demos.image_review import dcr

    method = dcr()
    run = verbalize(
        method, vehicles.dataset()["x3"], names=["A", "B", "C"], target="Bicycle"
    )
    assert "bound" not in run["focus"]
    assert run["source"]["rule"] is None


def test_counting_replays_use_only_one_term_per_reader_and_reader_outputs():
    path = (
        Path(__file__).resolve().parents[1] / "examples/web/recordings-triangles.json"
    )
    runs = json.loads(path.read_text())
    totals = {"ice": 0.9907, "mcd": -1.32, "ace": -0.1728, "craft": 0.0513}
    for method, total in totals.items():
        run = next(iter(runs[method].values()))
        source = run["source"]
        replies = iter(
            s["raw"]
            for t in run["traces"]
            for s in t["stages"] + t["synthesis"]
            if s["question"]
        )

        def replay(prompt, inputs):
            assert source["target"] not in prompt + str(inputs)
            return next(replies)

        # These historical trials have their own recorded prompts. Replay the
        # exact evidence and replies, independently of today's summary layout.
        actual = coverage_traces(source, replay)
        for before, after in zip(run["traces"], actual, strict=True):
            for key in ("focus", "balance"):
                assert before[key] == after[key]
            for key in ("stages", "synthesis"):
                for old, new in zip(before[key], after[key], strict=True):
                    assert {**new, "question": old["question"]} == old
                    assert bool(new["question"]) == bool(old["question"])
        for trace in run["traces"]:
            assert len(trace["focus"]["concepts"]) == len(trace["stages"])
            assert trace["synthesis"][0]["inputs"] == [
                s["raw"] for s in trace["stages"]
            ]
            assert trace["balance"]["total"] == pytest.approx(total, abs=0.001)


def test_wrong_generated_text_cannot_change_computed_arithmetic():
    source = evidence(
        dict(phi=[3.5, -4, 2], f=2457), ["A", "B", "C"], "T", additive_bias=0.25
    )
    trace = compose(source, lambda *_: "The score is 99.", coverage=0.75)
    assert trace["balance"]["total"] == 1.75
    assert trace["balance"]["selected"] == -0.25
    assert trace["synthesis"][0]["raw"] == "The score is 99."
    assert "2457" not in str(trace)


def test_named_replays_match_their_signed_evidence_and_writer_inputs():
    file = (
        Path(__file__).resolve().parents[1] / "examples/web/recordings-highlights.json"
    )
    runs = json.loads(file.read_text())
    for method in runs.values():
        for item in method.values():
            source = item["source"]
            for trace in item["traces"]:
                assert trace["focus"]["concepts"] == [
                    s["concept"] for s in trace["stages"]
                ]
                if not trace["stages"]:
                    continue
                for reader in trace["stages"]:
                    index = reader["concept"]
                    term = source["groups"]["Attribution"][index]["value"]
                    sign = "raises" if term > 0 else "lowers"
                    assert reader["inputs"][0] == (
                        f"{source['names'][index]} {sign} the score by {abs(term):.4g}."
                    )
                    assert all(
                        cue.startswith("Strongest spatial evidence:")
                        for cue in reader["inputs"][1:]
                    )
                assert trace["synthesis"][0]["inputs"] == [
                    reader["raw"] for reader in trace["stages"]
                ]
