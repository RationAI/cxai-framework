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

    meeting = (ROOT / "docs/meeting.html").read_text()
    demo = (ROOT / "docs/demo.html").read_text()
    assert len(payload(meeting, "slides")) == 11 and not payload(demo, "slides")
    for asset in ["demo.js", "prose.js", "demo.css"]:
        for page in [demo, meeting]:
            assert (HERE / asset).read_text() in page
    assert (
        payload(meeting, "data")
        == payload(demo, "data")
        == json.loads(json.dumps(demo_data()))
    )


def test_bookmarked_contrasts():
    data = payload((ROOT / "docs/demo.html").read_text(), "data")
    pairs = data["pairs"]["cases"]
    assert pairs["biased-ice5-red-orange"]["score"] > 0
    purple = pairs["biased-ice5-red-purple"]
    ice = pairs["biased-ice3-red-purple"]
    assert ice["score"] == purple["score"] < 0 < ice["trace"]["totals"][0]
    assert purple["trace"]["totals"][0] == pytest.approx(purple["score"])
    a, b = (data["words"][key] for key in ["into", "from"])
    assert a["scores"] == [4, 2] and b["scores"] == [2, 4]
    assert a["axbench"]["trace"] == b["axbench"]["trace"]
    assert "pilot" not in a["axbench"] and "pilot" not in data["pairs"]
    for key, case in pairs.items():
        if key.endswith(("ice3-mixed-purple", "ice3-split-purple")):
            assert case["terms"] == [] and "trace" not in case
            continue
        trace = case["trace"]
        text = trace["writer"]["raw"].lower()
        assert "named concept" not in text
        assert len(trace["readers"]) == len(case["terms"])
        for reader, term in zip(trace["readers"], case["terms"], strict=True):
            assert reader["name"] and reader["name"] in reader["inputs"][0]
            assert f"{term['value']:+.3f}" in reader["inputs"][-1]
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
    from meeting_agent import meeting_run, selections, select
    from cxai.agent import READ, WRITE
    from meeting_pairs import NAME
    from serve_explorer import demo_examples

    data = demo_examples()
    refs = data["pairs"]["refs"]
    assert {r["question"] for r in refs.values()} == {NAME}
    seen = {}

    def vision(images, *, prompt):
        assert prompt == NAME
        return next(v["raw"] for v in refs.values() if [v["image"]] == images)

    def replay(question, inputs):
        row = next(replies)
        assert row["question"] == question and row["inputs"] == list(inputs)
        assert seen.setdefault((question, inputs), row["raw"]) == row["raw"]
        return row["raw"]

    for choice in selections(data):
        case, source, names = select(data, choice)
        assert not {"first", "full", "numbers", "alternate_writer"}.intersection(case)
        saved = case.get("trace")
        if not source.concepts:
            assert saved is None
            assert meeting_run(data, choice, None)["trace"] is None
            continue
        assert len(saved["readers"]) == len(source.concepts)
        assert {reader["question"] for reader in saved["readers"]} == {READ}
        writer = saved["writer"]
        assert writer["question"] == WRITE
        assert writer["inputs"][1:-1] == [r["raw"] for r in saved["readers"]]
        replies = iter([*saved["readers"], writer])
        assert meeting_run(data, choice, replay, vision) == dict(
            trace=saved, names=names
        )
        assert next(replies, None) is None
    with pytest.raises(ValueError):
        meeting_run(data, ["pairs", "balanced", "ice5", "purple", "prompt-b"], replay)


def test_ice_ranks_share_a_fit_sample_and_keep_the_most_frequent_axes():
    data = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]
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
                assert ("trace" in case) == bool(retained)
                if retained:
                    assert case["trace"]["totals"][0] == pytest.approx(
                        sum(retained.values())
                    )


def test_grouping_keeps_the_scores_but_loses_the_distinction_in_the_name():
    data = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]
    assert data["pairNames"]["5"] == data["pairNames"]["2"] == "Red-blue triangle pair"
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
            i = next(i for i, t in enumerate(grouped["terms"]) if t["key"] == axis)
            assert grouped["trace"]["readers"][i]["name"] == data["pairNames"][axis]
    case = data["cases"]["balanced-ice5grouped-purple"]
    assert case["matches"] and data["labels"]["purple"].startswith("Blue pair")
    reply = case["trace"]["writer"]["raw"]
    assert data["pairNames"]["5"] in reply
    assert all(f"{term['value']:+.3f}" in reply for term in case["terms"])


def test_writer_misstates_a_contribution_but_preserves_the_total():
    data = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]
    assert data["images"]["split-orange"] != data["images"]["mixed-orange"]
    a, b = (
        data["cases"]["balanced-ice5-" + key]
        for key in ["split-orange", "mixed-orange"]
    )
    assert not a["matches"] and not b["matches"]
    assert a["score"] == b["score"] < 0
    assert a["trace"]["writer"]["question"] == b["trace"]["writer"]["question"]
    assert [t["value"] for t in a["terms"]] == [t["value"] for t in b["terms"]]
    assert [t["mask"] for t in a["terms"]] != [t["mask"] for t in b["terms"]]
    for case in (a, b):
        trace = case["trace"]
        assert trace["totals"][0] == pytest.approx(case["score"])
        assert f"{case['score']:+.3f}" in trace["writer"]["raw"]
        for term, reader in zip(case["terms"], trace["readers"], strict=True):
            assert f"{term['value']:+.3f}" in reader["raw"]
            assert reader["raw"] in trace["writer"]["inputs"]
    pair, diamond = [f"{term['value']:+.3f}" for term in a["terms"]]
    faithful, mistaken = (case["trace"]["writer"]["raw"] for case in (a, b))
    assert pair in faithful and diamond in faithful
    assert pair not in mistaken and mistaken.count(diamond) == 2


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
        assert meeting_run(data, choice, collect) == before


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

    pairs = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]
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
    pairs = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]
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
    cases = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]["cases"]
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

    pairs = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]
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
    data = payload((ROOT / "docs/demo.html").read_text(), "data")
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

    demo = (ROOT / "docs/demo.html").read_text()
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
