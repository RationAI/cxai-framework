"""Smoke tests for the standalone review page shipped with the source tree."""

import base64
import gzip
import json
from pathlib import Path

import pytest
import torch
from cxai_demos.index import VARIANTS
from cxai_demos.review import run_pair, target_choices


@pytest.mark.parametrize("method", ["ice", "mcd", "ace", "craft"])
def test_explorer_has_current_methods_and_matches_examples(method):
    root = Path(__file__).resolve().parents[1]
    page = (root / "docs/index.html").read_text(encoding="utf-8")
    for source in ("explorer.js", "verbalize.js", "style.css"):
        assert (root / "examples/web" / source).read_text(encoding="utf-8") in page
    payload = page.split('<script id="data" type="application/json">', 1)[1]
    data = json.loads(payload.split("</script>", 1)[0])
    cases = {item["id"]: item for item in data["cases"]}
    assert set(cases) == {case.id for case in VARIANTS}

    variant = next(case for case in VARIANTS if case.id == method)
    samples = json.loads(gzip.decompress(base64.b64decode(cases[method]["samples"])))
    scenes = {"k1", "k2", "k3", "k4"}
    photos = {"china", "flower"} if method == "ice" else set()
    pairs = next(d for d in data["datasets"] if d["id"] == "triangles")
    assert samples.keys() == data["vehicles"].keys() | photos | scenes | set(
        pairs["inputs"]
    )
    for i, key in enumerate(sorted(scenes)):
        sample = samples[key]
        for j, (target, (original, extended)) in enumerate(sample["targets"].items()):
            assert (target.lower() in sample["objects"]) == bool(i & (2 >> j))
            assert original["f"] == extended["f"]
            assert abs(extended["f_A"] - extended["recovered"]) < 1e-4
            if method == "mcd":
                assert sample["concepts"][-1] == "Residual"
                assert abs(extended["f"] - extended["recovered"]) < 1e-4
                maps = torch.tensor(extended["attribution_maps"])
                assert maps.shape == (48, 48, 5)
                torch.testing.assert_close(
                    maps.sum((0, 1)), torch.tensor(extended["phi"])
                )
    for target, configured, image in target_choices(variant, "x3"):
        _, _, reports = run_pair(configured, image)
        saved = samples["x3"]["targets"][target]
        for report, row in zip(reports, saved, strict=True):
            for key in ("f", "f_A", "recovered", "phi"):
                assert (key in row) == (key in report)
                if key in report:
                    assert row[key] == report[key].tolist()

    for sample in samples.values():
        if method in ("ace", "craft") and "objects" not in sample:
            assert "naming" not in sample
            continue
        naming = sample["naming"]
        for target, (_, extended) in sample["targets"].items():
            for route in ("presence", "attribution"):
                blocks = naming[route] if route == "presence" else naming[route][target]
                trace = extended["language"][route]
                assert len(trace["names"]) == len(blocks) == len(sample["concepts"])
                assert "scores" not in trace["source"]
                assert [t["focus"] for t in trace["baseline"]] == [
                    t["focus"] for t in extended["language"]["baseline"]
                ]
                for i, block in enumerate(blocks):
                    assert bool(block["references"]) == bool(block["panel"])
                    assert (block["label"] or "").strip().removesuffix(".") in trace[
                        "names"
                    ][i]
                    keys = (
                        {f"ref{i+1}" for i in range(48)}
                        if "objects" in sample
                        else samples
                    )
                    assert all(key in keys for key, _ in block["references"])


def test_dataset_model_picker_covers_all_examples_with_consistent_predictions():
    """Each method/input pair is reachable exactly once, under the right predictor."""
    import math

    from cxai_demos.explorer import explorer_datasets

    root = Path(__file__).resolve().parents[1]
    page = (root / "docs/index.html").read_text(encoding="utf-8")
    payload = page.split('<script id="data" type="application/json">', 1)[1]
    data = json.loads(payload.split("</script>", 1)[0])
    web = root / "examples/web"
    triangles = json.loads((web / "triangles.json").read_text())
    assert data["datasets"] == explorer_datasets(
        data,
        json.loads((web / "photos.json").read_text()),
        {
            k: json.loads(gzip.decompress(base64.b64decode(v)))
            for k, v in json.loads((web / "kandinsky.json").read_text())[
                "samples"
            ].items()
        },
        {
            k: json.loads(gzip.decompress(base64.b64decode(v)))
            for k, v in triangles["cases"]["ice"]["samples"].items()
        },
        triangles["stats"],
    )
    expected, actual = set(), set()
    # Keep only the original predictions, not the arrays for all methods.
    predictions = {}
    for case in data["cases"]:
        samples = json.loads(gzip.decompress(base64.b64decode(case["samples"])))
        for key, sample in samples.items():
            pair = case["id"], key
            expected.add(pair)
            predictions[pair] = {
                name: rows[0]["f"] for name, rows in sample["targets"].items()
            }
    for dataset in data["datasets"]:
        assert dataset["default"] in dataset["inputs"]
        assert set(dataset["references"]) == set(dataset["inputs"])
        assert dataset["description"]
        assert all(m["task"] or dataset["task"] for m in dataset["models"])
        for key, reference in dataset["references"].items():
            assert reference["facts"]
            if dataset["id"] == "vehicles":
                assert reference["label"] == (
                    "Motorcycle" if key == "x4" else "Bicycle"
                )
            elif dataset["id"] == "kandinsky":
                for t, bit in (("Red triangle", 2), ("Blue square", 1)):
                    answer = "yes" if (int(key[1]) - 1) & bit else "no"
                    assert f"{t} · {answer}" in reference["label"]
            elif dataset["id"] == "triangles":
                assert reference["label"].startswith(
                    "Yes" if reference["facts"].count("triangle") >= 2 else "No"
                )
            else:
                assert reference["label"] is None
        assert len({m["id"] for m in dataset["models"]}) == len(dataset["models"])
        for model in dataset["models"]:
            for key in dataset["inputs"]:
                first, *others = model["methods"]
                reference = predictions[first, key]
                for method in model["methods"]:
                    pair = method, key
                    assert pair not in actual
                    actual.add(pair)
                for other in others:
                    outputs = predictions[other, key]
                    assert outputs.keys() == reference.keys()
                    for target, score in outputs.items():
                        assert math.isclose(score, reference[target], abs_tol=1e-10), (
                            model["id"],
                            key,
                            first,
                            other,
                            target,
                        )
    assert actual == expected


def test_saved_vehicle_context_and_counting_ballots_match_live_input(monkeypatch):
    from cxai_demos.visual_naming import TILE_PROMPT

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from serve_explorer import visual_reading
    from build_explorer import unpack

    payload = (
        (root / "docs/index.html")
        .read_text()
        .split('<script id="data" type="application/json">', 1)[1]
        .split("</script>", 1)[0]
    )
    cases = {item["id"]: item for item in json.loads(payload)["cases"]}
    for method, key, route in [
        ("craft", "t123", "presence"),
        ("mcd", "x3", "context"),
        ("ice", "x3", "context"),
    ]:
        sample = unpack(cases[method]["samples"])[key]
        target = next(iter(sample["targets"]))
        saved = sample["targets"][target][1]["language"]
        blocks = sample["naming"][route]
        expected = blocks[0].get("observations", [blocks[0]["label"]])
        calls = []

        def vision(images, *, prompt):
            assert len(images) == 1 and images[0].startswith("data:image/png;base64,")
            assert prompt == (
                TILE_PROMPT if route == "presence" else blocks[0]["crop_prompt"]
            )
            calls.append(images[0])
            return expected[len(calls) - 1]

        result = visual_reading(sample, target, route, vision, [0])
        assert len(calls) == len(expected)
        assert result["source"] == saved[route]["source"]
        assert result["observations"][1:] == [None] * (len(blocks) - 1)
        assert (
            saved[route]["baseline"][-1]["balance"] == saved["baseline"][-1]["balance"]
        )
