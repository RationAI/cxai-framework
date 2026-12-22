"""The live and offline views should show the same evidence as the underlying demos."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def payload(page, key):
    return json.loads(
        page.split(f'<script id="{key}" type="application/json">')[1].split(
            "</script>"
        )[0]
    )


def test_meeting_offline_replays(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting import demo_data, HERE

    demo = (ROOT / "docs/index.html").read_text()
    from meeting_recordings import replay

    assert 'id="intro"' in demo and 'id="lab" hidden' in demo
    assert demo.count('class="slide"') == 9
    assert 'href="#tour/1">Jump to demo' in demo
    assert 'id="trace-link"' in demo and 'id="start"' in demo
    assert {p.name for p in (ROOT / "docs").glob("*.html")} == {"index.html"}
    for asset in [
        "demo.js",
        "prose.js",
        "live.js",
        "gallery.js",
        "tour.js",
        "demo.css",
    ]:
        assert (HERE / asset).read_text() in demo
    assert payload(demo, "gallery") == json.loads((HERE / "gallery.json").read_text())
    data = payload(demo, "data")
    from meeting_agent import add_selection_data

    rebuilt = demo_data()
    located = replay(rebuilt, HERE / "observations.json", agent="located")
    assert payload(demo, "located-recordings") == json.loads(json.dumps(located))
    add_selection_data(rebuilt, located)
    assert data == json.loads(json.dumps(rebuilt))
    assert payload(demo, "observed") == replay(data, HERE / "observations.json")
    assert payload(demo, "context-recordings") == replay(
        data, HERE / "observations.json", agent="context"
    )
    assert payload(demo, "blind-recordings") == replay(
        data, HERE / "observations.json", agent="blind"
    )


def test_bookmarked_contrasts():
    data = payload((ROOT / "docs/index.html").read_text(), "data")
    pairs = data["pairs"]["cases"]
    assert pairs["biased-ice5-red-orange"]["score"] > 0
    purple = pairs["biased-ice5-red-purple"]
    ice = pairs["biased-ice3-red-purple"]
    assert ice["score"] == purple["score"] < 0 < ice["trace"]["totals"][0]
    assert purple["trace"]["totals"][0] == pytest.approx(purple["score"])
    a, b = (data["words"][key] for key in ["into", "from"])
    assert a["scores"] == [4, 2] and b["scores"] == [2, 4]
    assert a["axbench"]["trace"]["writer"] == b["axbench"]["trace"]["writer"]
    assert a["axbench"]["trace"]["reporter"] != b["axbench"]["trace"]["reporter"]
    assert "pilot" not in a["axbench"] and "pilot" not in data["pairs"]
    for key, case in pairs.items():
        if key.endswith(("ice3-mixed-purple", "ice3-split-purple")):
            assert case["terms"] == [] and not case["trace"]["selected"]
            continue
        trace = case["trace"]
        text = trace["writer"]["text"].lower()
        assert "named concept" not in text
        assert len(trace["readers"]) == len(case["terms"])
        for reader, pair in zip(trace["readers"], trace["writer"]["rows"], strict=True):
            term = case["concepts"][reader["index"]]
            assert reader["name"] and reader["name"] in reader["inputs"][0]
            assert f"{term['value']:+.3f}" in pair["value"]
            assert all("logit" not in s for s in reader["inputs"])
    for row in (a, b):
        for method in ("axbench", "cbllm-gen", "direction"):
            sums = [sum(t["values"][i] for t in row[method]["blocks"]) for i in [0, 1]]
            assert sums == pytest.approx(
                row["scores"] if method == "direction" else [3, 3]
            )
    assert data["vehicles"]["x3"]["ice"]["recovered"] == 3
    assert data["vehicles"]["x3"]["mcd"]["recovered"] == 5


def test_same_protocol_for_every_selection(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_agent import meeting_run, selections, prepare
    from cxai.agents import select
    from meeting_pairs import NAME
    from serve_explorer import demo_examples

    data = demo_examples()
    refs = data["pairs"]["refs"]
    assert {r["question"] for r in refs.values()} == {NAME}

    for ref in refs.values():
        assert ref["presence"] == [1, 1, 1, 0, 0, 0]
        assert len(set(ref["indices"])) == 6
        assert ref["image"] != ref["contrast"]

    for choice in selections(data):
        case, names, rule, scores, observations, relevance, values, _ = prepare(
            data, choice
        )
        saved = case["trace"]
        assert saved["selected"] == sorted(select(relevance))
        assert saved["reporter"]["original"] == rule.format(scores[0])
        assert saved["induced"] == rule.format(scores[1])
        assert saved["reporter"]["recovered"] == rule.format(scores[2])
        writer = saved["writer"]
        assert set(writer) == {"rows", "text"}
        assert [r["index"] for r in saved["readers"]] == saved["selected"]
        for i, reader, pair in zip(
            saved["selected"], saved["readers"], writer["rows"], strict=True
        ):
            assert reader["name"] == observations[i][0]
            assert pair["description"] == reader["description"]
            assert pair["value"] == rule.format(values[i], signed=rule.bias is not None)

            assert reader["name"] in reader["description"]
            assert reader["name"] in writer["text"]
        assert meeting_run(data, choice) == dict(trace=saved, names=names)
    with pytest.raises(ValueError):
        meeting_run(data, ["pairs", "balanced", "ice5", "purple", "prompt-b"])


def test_ice_ranks_share_a_fit_sample_and_keep_the_most_frequent_axes():
    data = payload((ROOT / "docs/index.html").read_text(), "data")["pairs"]
    fit = data["fit"]
    assert fit["samples"] == 320
    assert sum(fit["counts"]) == 2 * fit["samples"]
    assert all(n > 0 for n in fit["counts"])
    for k in (3, 5):
        axes = fit["axes"][str(k)]
        assert len(set(axes)) == k
        assert sorted(fit["counts"][i] for i in axes) == sorted(fit["counts"])[-k:]
        for model in ("balanced", "biased"):
            for key in data["images"]:
                case = data["cases"][f"{model}-ice{k}-{key}"]
                full = data["cases"][f"{model}-ice5-{key}"]
                assert case["size"] == k
                assert case["score"] == full["score"]
                retained = {
                    t["key"]: t["value"] for t in full["terms"] if int(t["key"]) in axes
                }
                assert {t["key"]: t["value"] for t in case["terms"]} == retained
                assert bool(case["trace"]["selected"]) == bool(retained)
                if retained:
                    assert case["trace"]["totals"][0] == pytest.approx(
                        sum(retained.values())
                    )


def test_grouping_keeps_the_scores_but_loses_the_distinction_in_the_name():
    data = payload((ROOT / "docs/index.html").read_text(), "data")["pairs"]
    assert (
        data["pairNames"]["5"]
        == data["pairNames"]["2"]
        == "Blue triangle, red triangle"
    )
    for model in ("balanced", "biased"):
        for key in data["images"]:
            base = data["cases"][f"{model}-ice5-{key}"]
            grouped = data["cases"][f"{model}-ice5grouped-{key}"]
            assert grouped["score"] == base["score"]
            assert grouped["trace"]["totals"] == base["trace"]["totals"]
            assert grouped["size"] == 4
            for before, after in zip(base["terms"], grouped["terms"], strict=True):
                axis = "5" if before["key"] in ("0", "1") else before["key"]
                assert after == dict(before, key=axis)
            axis = "5" if base["matches"] else "2"
            i = grouped["trace"]["selected"].index(
                next(i for i, t in enumerate(grouped["concepts"]) if t["key"] == axis)
            )
            assert grouped["trace"]["readers"][i]["name"] == data["pairNames"][axis]
    case = data["cases"]["balanced-ice5grouped-purple"]
    assert case["matches"] and data["labels"]["purple"].startswith("Blue pair")
    reply = str(case["trace"]["writer"]["rows"])
    assert data["pairNames"]["5"] in reply
    assert all(f"{term['value']:+.3f}" in reply for term in case["terms"])


def test_moved_triangles_preserve_values_but_change_reader_descriptions():
    data = payload((ROOT / "docs/index.html").read_text(), "data")["pairs"]
    assert data["images"]["split-orange"] != data["images"]["mixed-orange"]
    a, b = (
        data["cases"]["balanced-ice5-" + key]
        for key in ["split-orange", "mixed-orange"]
    )
    assert not a["matches"] and not b["matches"]
    assert a["score"] == b["score"] < 0
    assert [t["value"] for t in a["terms"]] == [t["value"] for t in b["terms"]]
    assert [t["mask"] for t in a["terms"]] != [t["mask"] for t in b["terms"]]
    for case in (a, b):
        trace = case["trace"]
        assert trace["totals"][0] == pytest.approx(case["score"])
        assert f"{case['score']:+.3f}" not in str(trace["writer"]["rows"])
    x, y = (case["trace"]["writer"]["rows"] for case in (a, b))
    assert [p["value"] for p in x] == [p["value"] for p in y]
    assert x[0]["description"] != y[0]["description"]


def test_writer_keeps_the_method_score_separate_from_the_model(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_agent import meeting_run
    from serve_explorer import demo_examples

    data = demo_examples()
    choice = ("pairs", "biased", "ice3", "red-purple")
    case = data["pairs"]["cases"]["biased-ice3-red-purple"]

    def collect(prompt, inputs):
        return " ".join(inputs)

    before = meeting_run(data, choice, collect)
    assert case["score"] < 0 < before["trace"]["totals"][0]
    with monkeypatch.context() as m:
        m.setitem(case, "score", 999)
        m.setitem(case, "matches", False)
        after = meeting_run(data, choice, collect)
        assert before["trace"]["reporter"] != after["trace"]["reporter"]
        for stage in ("readers", "selected", "writer"):
            assert before["trace"][stage] == after["trace"][stage]


@pytest.fixture(scope="module")
def evaluated_pairs():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        from meeting_pairs import inputs

        return inputs()


def test_pair_detector_is_sensitive_to_each_triangle(evaluated_pairs):
    pairs = evaluated_pairs
    assert len(set(pairs["images"].values())) == 8
    for key, original in pairs["images"].items():
        checks = pairs["checks"][key]
        assert checks[0]["image"] == original
        assert len({c["image"] for c in checks}) == 3
        assert all(c["matches"] != checks[0]["matches"] for c in checks[1:])
        assert all(c["pair"] != checks[0]["pair"] for c in checks[1:])
        assert pairs["swaps"][pairs["swaps"][key]] == key


def test_pattern_masks_match_the_displayed_tiles():
    import base64
    from io import BytesIO

    import numpy as np
    from PIL import Image
    from cxai_demos.kandinsky_pairs import PALETTE, TILE

    pairs = payload((ROOT / "docs/index.html").read_text(), "data")["pairs"]
    positions = set()
    for key, url in pairs["images"].items():
        image = np.array(Image.open(BytesIO(base64.b64decode(url.split(",")[1]))))
        centers = image[TILE // 2 :: TILE, TILE // 2 :: TILE, :3] / 255
        tiles = np.linalg.norm(centers[..., None, :] - PALETTE.numpy(), axis=-1).argmin(
            -1
        )
        positions.add(tuple((tiles < 2).flatten()))
        triangles = sorted(tiles[tiles < 2].tolist())
        pair = {(0, 0): "0", (1, 1): "1", (0, 1): "2"}[tuple(triangles)]
        diamond = "3" if key.endswith("orange") else "4"
        for model in ("balanced", "biased"):
            for method in ("ice5", "ice3"):
                case = pairs["cases"][f"{model}-{method}-{key}"]
                expected = {pair, diamond}
                if method == "ice3":
                    expected -= {"2", "4"}
                assert {term["key"] for term in case["terms"]} == expected
                for term in case["terms"]:
                    mask = (
                        tiles < 2 if term["key"] == pair else tiles == int(diamond) - 1
                    )
                    np.testing.assert_array_equal(np.asarray(term["mask"]) > 0, mask)
    assert len(positions) == 4


def test_correct_answer_can_hide_a_diamond_shortcut(evaluated_pairs):
    pairs = payload((ROOT / "docs/index.html").read_text(), "data")["pairs"]
    checks = evaluated_pairs["checks"]
    for key, flips in [("balanced", 0), ("biased", 256)]:
        stats = pairs["stats"][key]
        assert stats["layouts"] == 256 and stats["flips"] == flips
        assert checks["orange"][0]["scores"][key] > 0
        for scene, edits in checks.items():
            for case in edits:
                yes = case["scores"][key] > 0
                assert yes == (
                    case["matches"] if key == "balanced" else scene.endswith("orange")
                )
            row = pairs["cases"][f"{key}-ice5-{scene}"]
            assert row["score"] == pytest.approx(row["trace"]["totals"][0])


def test_ice_omits_the_diamond_but_preserves_the_decision():
    cases = payload((ROOT / "docs/index.html").read_text(), "data")["pairs"]["cases"]
    full, ice = cases["balanced-ice5-purple"], cases["balanced-ice3-purple"]
    assert full["score"] == ice["score"] > ice["trace"]["totals"][0] > 0
    pair, diamond = full["terms"]
    assert ice["terms"][0]["key"] == pair["key"] and len(ice["terms"]) == 1
    assert ice["trace"]["totals"][0] == pytest.approx(pair["value"])
    assert ice["score"] - ice["trace"]["totals"][0] == pytest.approx(diamond["value"])
    assert len(ice["trace"]["readers"]) == 1


def test_vehicle_gallery_matches_review_and_scoring_rules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from cxai_demos.index import VARIANTS
    from serve_explorer import demo_examples

    data = demo_examples()
    methods = data["vehicleMethods"]
    assert set(methods) == {case.id for case in VARIANTS if case.domain == "vehicles"}
    for drawing in data["vehicles"].values():
        for key, info in methods.items():
            entry = drawing[key]
            if info["shared"]:
                assert entry["scores"] == pytest.approx(drawing["scores"])
            assert entry["scores"][entry["answer"]] == max(entry["scores"].values())
            terms = [term["value"] for term in entry["terms"]]
            expected = min(terms) if key == "dcr" else entry["reference"] + sum(terms)
            assert entry["recovered"] == pytest.approx(expected)
            assert all(0 <= term["presence"] <= 1 for term in entry["terms"])
            assert entry["trace"]["totals"] == pytest.approx([expected])


def test_selected_ice_fields_preserve_support_attribution_and_relevance():
    import numpy as np

    pairs = payload((ROOT / "docs/index.html").read_text(), "data")["pairs"]
    axes = {"ice3": "013", "ice5": "01234", "ice5grouped": "5234"}
    for key, case in pairs["cases"].items():
        method = key.split("-")[1]
        assert [c["key"] for c in case["concepts"]] == list(axes[method])
        assert case["f_A"] == pytest.approx(
            case["bias"] + sum(c["value"] for c in case["concepts"])
        )
        active = {t["key"]: t for t in case["terms"]}
        mass = sum(abs(t["value"]) for t in active.values())
        for field in case["concepts"]:
            assert "name" not in field
            assert np.mean(field["representation"]) == pytest.approx(
                field["activation"]
            )
            term = active.get(field["key"])
            support = np.array(field["support"])
            attribution = np.array(field["attribution"])
            assert support.shape == attribution.shape == (2, 2)
            assert attribution.sum() == pytest.approx(field["value"])
            np.testing.assert_allclose(
                field["relevance"], term["mask"] if term else np.zeros((2, 2))
            )
            assert field["activation"] == (0.5 if term else 0)
            np.testing.assert_array_equal(support, attribution != 0)
            if term:
                assert attribution.sum() == pytest.approx(term["value"])
                np.testing.assert_allclose(abs(attribution) / mass, term["mask"])


def test_meeting_localizations_cover_every_concept():
    data = payload((ROOT / "docs/index.html").read_text(), "data")
    for drawing in data["vehicles"].values():
        for method in data["vehicleMethods"]:
            entry = drawing[method]
            assert {"concept_maps", "attribution_maps", "relevance_maps"} <= (
                entry["maps"].keys() | entry["undefined"].keys()
            )
            for field in entry["maps"].values():
                assert len(field["images"]) == len(entry["terms"])
                assert all(url.startswith("data:image/png;") for url in field["images"])
    for row in data["words"].values():
        for key in ("direction", "cbllm-gen", "axbench"):
            item = row[key]
            first, second = item["outputs"]
            for name in ("native_scores", "c", "r"):
                assert first[name] == second[name]
            for i, out in enumerate(item["outputs"]):
                assert len(out["attribution_maps"]) == len(row["tokens"])
                for j, t in enumerate(item["blocks"]):
                    assert sum(m[j] for m in out["attribution_maps"]) == pytest.approx(
                        t["values"][i]
                    )


def test_full_numeric_output_is_independent_of_calls(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from build_explorer import unpack

    demo = (ROOT / "docs/index.html").read_text()
    data = payload(demo, "data")
    assert "model-tests" not in demo
    assert "checks" not in data["pairs"] and "swaps" not in data["pairs"]
    for drawing in data["vehicles"].values():
        for key in data["vehicleMethods"]:
            entry = drawing[key]
            values = unpack(entry["numeric"])
            assert not {"name", "trace", "f", "z"} & values.keys()
            assert values["phi"] == pytest.approx([t["value"] for t in entry["terms"]])
            assert values["recovered"] == pytest.approx(entry["recovered"])
    for model in data["digits"]["models"].values():
        for sample in model["samples"].values():
            for method, size in (("ice", 6), ("cbm", 20)):
                entry = sample[method]
                values = entry["output"]
                assert len(values["phi"]) == size
                assert sum(values["phi"]) == entry["recovered"]
                assert len(entry["reader_ids"]) == len(entry["trace"]["readers"])


def test_selector_threshold_changes_omission_but_not_full_recovery(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_agent import meeting_run
    from serve_explorer import demo_examples

    data = demo_examples()
    choice = ("pairs", "balanced", "ice5", "purple")
    all_terms = meeting_run(data, choice)["trace"]
    filtered = meeting_run(data, choice, threshold=0.5)["trace"]
    assert all_terms["reporter"]["recovered"] == filtered["reporter"]["recovered"]
    assert "contribute +0.332" in filtered["reporter"]["text"]
    assert all_terms["selected"] == [1, 4]
    assert filtered["selected"] == [1]
    assert filtered["writer"]["rows"] == all_terms["writer"]["rows"][:1]
    assert "diamond" not in str(filtered["writer"])


def test_dcr_and_probability_projection():
    data = payload((ROOT / "docs/index.html").read_text(), "data")
    dcr = data["vehicles"]["x3"]["dcr"]["trace"]
    assert dcr["selected"] == [1, 2]
    assert dcr["writer"]["rows"][0]["value"] == dcr["writer"]["rows"][1]["value"]
    assert data["vehicles"]["x1"]["dcr"]["trace"]["selected"] == [2]
    trace = data["vehicles"]["x3"]["face"]["trace"]
    face = trace["reporter"]
    assert (face["original"], trace["induced"], face["recovered"]) == (
        "Score 0.668",
        "Score 0.630",
        "Score 0.627",
    )


def test_observers_are_blind_and_readers_receive_only_text(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_observer import observed_run
    from cxai.agents.observation import IMAGE_CLAUSE_PROMPT, IMAGE_PROMPT
    from serve_explorer import demo_examples
    from cxai.agents.reading import INTERPRET

    data = demo_examples()
    seen = []

    def vision(prompt, image):
        assert prompt in (IMAGE_PROMPT, IMAGE_CLAUSE_PROMPT)
        assert image.startswith("data:image/png;base64,")
        seen.append("observer")
        return "a triangle" if prompt == IMAGE_PROMPT else "where a triangle appears"

    def language(prompt, inputs):
        assert prompt == INTERPRET
        assert len(inputs) == 5 and all(isinstance(s, str) for s in inputs)
        assert inputs[2] == "Concept observation: a triangle"
        assert inputs[4] == "Relevance observation: a triangle"
        assert not any("data:image" in s or "logit" in s for s in inputs)
        seen.append("reader")
        return "unclear"

    case = ("pairs", "balanced", "ice5", "purple")
    with pytest.raises(ValueError, match="relevance_maps"):
        observed_run(data, case, vision, language, realization="original")
    with pytest.raises(ValueError, match="concept_maps"):
        observed_run(
            data,
            ("vehicles", "parts", "senn", "x1"),
            vision,
            language,
            realization="extended",
        )
    assert not seen
    out = observed_run(data, case, vision, language, realization="extended")
    assert seen == ["observer", "reader"] * 2
    assert all(r["relevanceView"] is None for r in out["readers"])
    assert "no clear match" in out["writer"]["text"]

    seen.clear()
    blind = observed_run(
        data, case, vision, language, realization="extended", agent="blind"
    )
    assert seen == ["observer"] * 2
    for reader in blind["readers"]:
        assert reader["question"] is reader["reply"] is None
        assert "conceptView" not in reader
        assert reader["name"] in reader["description"]
        assert reader["relevanceView"]["observation"] == "where a triangle appears"
        # A bare guess gives no extra detail and does not support a different label.
        assert "where a triangle" not in reader["description"]


def test_missing_inputs_are_profile_specific(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_agent import selections, lookup
    from meeting_realizations import missing
    from cxai.agents.observation import localized

    demo = (ROOT / "docs/index.html").read_text()
    data = payload(demo, "data")
    observed = payload(demo, "observed")
    blind = payload(demo, "blind-recordings")
    for choice in selections(data):
        row = lookup(data, choice)
        for version in ("original", "extended"):
            for agent in ("observer", "peaks", "blind"):
                assert row["missing"][version][agent] == missing(
                    choice, row, agent, extended=version == "extended"
                )
        key = "/".join(choice)
        assert (key in blind) == (not row["missing"]["extended"]["blind"])
        if key in blind:
            readers = blind[key]["readers"]
            assert [r["index"] for r in readers] == row["trace"]["selected"]
            assert [r["value"] for r in blind[key]["writer"]["rows"]] == [
                r["value"] for r in row["trace"]["writer"]["rows"]
            ]
        assert (key in observed) == (not row["missing"]["extended"]["observer"])
        record = observed.get(key)
        if record:
            for single, dual in zip(
                blind[key]["readers"], record["readers"], strict=True
            ):
                assert single["index"] == dual["index"]
                assert single["name"] == dual["name"]
                assert single["question"] is single["reply"] is None
                assert "conceptView" not in single
            assert [r["index"] for r in record["readers"]] == row["trace"]["selected"]
            assert [r["value"] for r in record["writer"]["rows"]] == [
                r["value"] for r in row["trace"]["writer"]["rows"]
            ]
    assert data["vehicles"]["x1"]["senn"]["missing"]["extended"] == {
        "observer": ["concept_maps"],
        "peaks": [],
        "blind": [],
    }
    assert "c" in data["vehicles"]["x1"]["ice"]["missing"]["original"]["observer"]
    assert (
        "concept_maps"
        not in data["vehicles"]["x1"]["ice"]["missing"]["original"]["observer"]
    )
    assert "pairs/balanced/ice5/purple" in observed
    assert "vehicles/parts/ice/x3" in observed
    assert "words/toy/direction/into" in observed
    with pytest.raises(ValueError, match="Missing localization"):
        localized(["x"], None)
    assert localized(["x"], [0])["observation"] == "No location highlighted."


def test_blind_reader_keeps_the_name_when_the_observation_differs():
    from cxai.agents import observe_and_describe
    from cxai.agents.observation import TEXT_CLAUSE_PROMPT

    calls = []

    def language(prompt, evidence):
        calls.append((prompt, evidence))
        return "a cup"

    def vision(*_):
        pytest.fail("A text example needs no image call")

    def read_at(field):
        return observe_and_describe(
            "Coffee", 0, ["a", "cup"], field, vision=vision, language=language
        )

    reader = read_at([0, 1])
    assert calls == [(TEXT_CLAUSE_PROMPT, ("Peak words in brackets: a [cup]",))]
    assert reader["question"] is reader["reply"] is None
    assert "“Coffee” has zero presence" in reader["description"]
    assert "where the phrase “a cup” ends." in reader["description"]
    for field in ([0, 0], [1, 1]):
        flat = read_at(field)
        assert "no distinct relevance peak" in flat["description"]
        assert "prompt" not in flat["relevance_view"]
    assert len(calls) == 1


def test_blind_profile_works_without_a_concept_map(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_observer import observed_run
    from serve_explorer import demo_examples

    data = demo_examples()
    choice = ("words", "toy", "direction", "into")
    row = data["words"]["into"]["direction"]
    for target in row["outputs"]:
        del target["concept_maps"]

    def language(prompt, evidence):
        assert len(evidence) == 1 and evidence[0].startswith("Peak words in brackets:")
        return "a token"

    run = observed_run(
        data, choice, None, language, realization="extended", agent="blind"
    )
    assert run["readers"]
    with pytest.raises(ValueError, match="concept_maps"):
        observed_run(
            data, choice, None, language, realization="extended", agent="observer"
        )
