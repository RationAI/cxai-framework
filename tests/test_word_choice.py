"""The paired language view must expose a missing clue without leaking the logits."""

import json
from pathlib import Path

import pytest

from cxai_demos.datasets import text
from cxai_demos.word_choice import compare_words, direction_sample, paired_evidence
from cxai_demos.text_instances import text_axbench, extend_text_axbench

WEB = Path(__file__).resolve().parents[1] / "examples/web"


@pytest.mark.parametrize(
    "key, expected", [("into", 2), ("from", -2), ("water", 2), ("neutral", 0)]
)
def test_extension_adds_one_probe_without_changing_predictor(key, expected):
    tokens = text.dataset()[key]
    sample = direction_sample(tokens, lambda *_: None)
    comparison = paired_evidence(sample, tokens)
    assert compare_words(comparison)["gap"] == pytest.approx(expected)
    assert compare_words(comparison[:2])["gap"] == pytest.approx(0)
    for target in text.TARGETS:
        default = extend_text_axbench(text_axbench(target))
        row = sample["targets"][target][1]
        assert row["f"] == default.predict(tokens)
        assert row["recovered"] == pytest.approx(float(row["f"]), abs=1e-10)
        assert default.attributions(tokens).tolist() == pytest.approx(
            row["phi"][:2].tolist()
        )
    if expected:
        assert comparison[-1]["token"] == ("into" if expected > 0 else "from")


def test_word_replay_keeps_predictor_and_candidate_names_out_of_calls():
    runs = json.loads((WEB / "recordings-words.json").read_text())
    assert len(runs) == 3 * len(text.dataset())
    for item in runs.values():
        trace = item["trace"]
        stages = trace["stages"]
        calls = []

        def replay(prompt, inputs):
            assert not any(
                word in (prompt + str(inputs)).lower() for word in text.TARGETS
            )
            calls.append(inputs)
            if len(calls) <= len(stages):
                return stages[len(calls) - 1]["raw"]
            assert inputs == tuple(s["raw"] for s in stages)
            return trace["summary"]

        assert compare_words(item["blocks"], replay) == trace
        assert len(calls) == (len(stages) + 1 if stages else 0)


def test_language_gallery_separates_the_three_checks_in_each_story():
    from cxai_demos.language_states import gallery

    stories = gallery(json.loads((WEB / "language-states.json").read_text()))
    page = (WEB.parents[1] / "docs/index.html").read_text()
    assert (WEB / "states.js").read_text() in page
    payload = page.split('<script id="data" type="application/json">', 1)[1]
    embedded = json.loads(payload.split("</script>", 1)[0])["languageStates"]
    assert embedded == json.loads(json.dumps(stories))
    assert set(stories) == {"tea", "mail", "file"}
    for story in stories.values():
        states = story["states"]
        assert set(states) == {format(i, "03b") for i in range(8)}
        for code, row in states.items():
            first, second = row["scores"]
            chosen = row["candidates"][int(second > first)]
            assert (chosen == row["answer"]) == (code[0] == "1")
            assert (row["scores"] == pytest.approx(row["recovered"])) == (
                code[1] == "1"
            )
            assert row["writer"]["accurate"] == (code[2] == "1")
            totals = [sum(b["values"][i] for b in row["blocks"]) for i in range(2)]
            assert totals == pytest.approx(row["recovered"])
            for i, report in enumerate(row["reports"]):
                assert report["f"] == row["scores"][i]
                assert report["f_A"] == pytest.approx(row["recovered"][i])
                for field in (
                    "native_maps",
                    "concept_maps",
                    "attribution_maps",
                    "relevance_maps",
                ):
                    assert len(report[field]) == len(row["tokens"])
                    assert all(
                        len(token) == len(row["blocks"]) for token in report[field]
                    )
                for j, concept in enumerate(row["blocks"]):
                    assert row["tokens"][concept["index"]] == concept["token"]
                    assert sum(
                        t[j] for t in report["attribution_maps"]
                    ) == pytest.approx(concept["values"][i])
                    assert max(t[j] for t in report["concept_maps"]) == pytest.approx(
                        report["c"][j]
                    )
            # Swapping the fact moves only the answer. Switching the prompt
            # changes only the writer's words, even when the method is lossy.
            swapped = states[format(int(code, 2) ^ 4, "03b")]
            assert swapped["answer"] != row["answer"]
            assert swapped["scores"] == row["scores"]
            assert swapped["inputs"] == row["inputs"]
            assert swapped["writer"] == row["writer"]
            other = states[format(int(code, 2) ^ 1, "03b")]
            assert row["reads"] == other["reads"]
            assert row["writer"]["output"] != other["writer"]["output"]
            assert len(row["reads"]) == len(row["blocks"])
