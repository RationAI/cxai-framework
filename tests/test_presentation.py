"""Presentation fixtures, model computations and the evidence boundary."""

from functools import lru_cache
import json
from pathlib import Path

import pytest
import torch

from cxai_demos.digit_sums import methods, pair_accuracy

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def examples():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        from presentation import presentation_data, render_presentation

        page = render_presentation(presentation_data())
    for name in ["presentation.css", "presentation.js"]:
        assert (ROOT / "examples/web" / name).read_text() in page
    payload = page.split('<script type="application/json" id="examples">', 1)[1]
    return json.loads(payload.split("</script>", 1)[0])


def test_sums_identical_prediction_different_explanation():
    # The six most frequent indicator directions span digits 4 through 9.
    reference = torch.eye(10).repeat_interleave(torch.arange(1, 11), dim=0)
    cbm, ice, _ = methods(torch.nn.Identity(), reference)
    pair = torch.eye(10)[[3, 9]]
    assert cbm.predict(pair) == ice.predict(pair) == 12
    assert cbm.recover_from_attributions(pair) == 12
    assert ice.recover_from_attributions(pair) == 9
    assert pair_accuracy(torch.tensor([2, 3, 7]), torch.tensor([3, 2, 7])) == dict(
        correct=1, total=3
    )


def test_presentation_recordings(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from serve_explorer import presentation_trace, replay_presentation

    data = examples()
    assert data["sums"] == json.loads((ROOT / "examples/web/sums.json").read_text())
    for dataset, models in [
        ("pairs", ["biased", "balanced"]),
        ("sums", ["cnn", "linear"]),
        ("vehicles", ["parts"]),
        ("triangles", ["count"]),
    ]:
        for model in models:
            samples = data[dataset]
            if dataset in ("sums", "pairs"):
                run = samples["models"][model]
                if dataset == "sums":
                    assert run["stats"]["correct"] / run["stats"]["total"] > 0.9
                samples = run["samples"]
            for key, sample in samples.items():
                for method in ("ice", "cbm" if dataset in ("sums", "pairs") else "mcd"):
                    entry = sample[method]
                    assert sum(t["value"] for t in entry["terms"]) + entry.get(
                        "reference", 0
                    ) == pytest.approx(entry["recovered"])
                    readers, question = presentation_trace(
                        data, [dataset, model, method, key, "writer"]
                    )
                    writer = entry["trace"]["writer"]
                    assert [r["raw"] for r in readers] == writer["inputs"]
                    calls = iter([*readers, writer])

                    def recorded(q, inputs):
                        expected = next(calls)
                        assert (
                            q == expected["question"]
                            and list(inputs) == expected["inputs"]
                        )
                        return expected["raw"]

                    assert (
                        replay_presentation(recorded, readers, question)
                        == writer["raw"]
                    )
    for choice in [
        [],
        ["sums", "cnn", "ice", "1292-648", "custom prompt"],
        ["vehicles", "parts", "image", "x3", "writer"],
    ]:
        with pytest.raises(ValueError):
            presentation_trace(data, choice)


def test_tour_contrasts():
    models = examples()["sums"]["models"]
    cnn, linear = (models[m]["samples"] for m in ["cnn", "linear"])
    first = cnn["1292-648"]
    assert first["answer"] == first["cbm"]["recovered"] == 7
    assert first["ice"]["recovered"] == 5
    assert first["ice"]["terms"] == [dict(name="Left digit 5", value=5)]
    assert cnn["489-1773"]["answer"] == 9 and linear["489-1773"]["answer"] == 11


def test_color_intervention_and_shared_agent(monkeypatch):
    from cxai_demos.kandinsky_pairs import scenes

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from record_pairs import build

    data = examples()["pairs"]
    test = scenes(256, 20)
    assert torch.equal(test.matches[::2], test.matches[1::2])
    different = (test.images[::2] != test.images[1::2]).any(-1)
    assert different.flatten(1).any(1).all()
    # Only orange pixels are replaced by purple.
    torch.testing.assert_close(
        test.images[::2][different].unique(dim=0), torch.tensor([[1.0, 0.54, 0.04]])
    )
    torch.testing.assert_close(
        test.images[1::2][different].unique(dim=0), torch.tensor([[0.52, 0.19, 0.80]])
    )
    models = data["models"]
    assert models["biased"]["stats"] == dict(correct=256, total=512, flips=256)
    assert models["balanced"]["stats"] == dict(correct=512, total=512, flips=0)
    purple = models["biased"]["samples"]["blue-purple"]
    assert purple["answer"] < 0 < purple["ice"]["recovered"]
    assert purple["cbm"]["recovered"] == pytest.approx(purple["answer"])
    recordings = {}
    for model in models.values():
        for sample in model["samples"].values():
            for method in ("ice", "cbm"):
                t = sample[method]["trace"]
                for r in [*t["readers"], t["writer"]]:
                    recordings[r["question"], tuple(r["inputs"])] = r["raw"]
    # Refit both heads and replay stored responses only when the prompts match.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        replay = build(lambda q, x: recordings[q, x])
    finally:
        torch.set_num_threads(threads)
    assert replay["images"] == data["images"]
    for model in models:
        run = replay["models"][model]
        assert run["stats"] == models[model]["stats"]
        for k, r in run["samples"].items():
            saved = models[model]["samples"][k]
            assert r["answer"] == pytest.approx(saved["answer"], abs=1e-4)
            for m in ["ice", "cbm"]:
                assert r[m]["trace"] == saved[m]["trace"]
                assert r[m]["recovered"] == pytest.approx(
                    saved[m]["recovered"], abs=1e-4
                )


def test_nsfr_subset_predictions_and_evidence(monkeypatch):
    from math import comb

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from serve_explorer import presentation_trace

    data = examples()
    assert data["nsfr"] == json.loads((ROOT / "examples/web/nsfr.json").read_text())
    for task, accuracy in [
        ("red-triangle", (39, 40)),
        ("twopairs", (20, 20)),
        ("closeby", (40, 40)),
    ]:
        run = data["nsfr"][task]
        scores, threshold = run["scores"], run["threshold"]
        n = sum(
            (v > threshold) == name.startswith("true/") for name, v in scores.items()
        )
        assert (n, len(scores)) == accuracy
        assert run["correct"] == n
        for key, sample in run["samples"].items():
            values, parts = sample["values"], sample["parts"]
            k = len(parts)
            assert len(values) == 1 << k
            assert values[-1] == pytest.approx(scores[key])
            positive = {m for m, v in enumerate(values) if v > threshold}
            assert sample["masks"] == sorted(
                m for m in positive if not any(j != m and j & m == j for j in positive)
            )
            for i, part in enumerate(parts):
                bit = 1 << i
                effect = sum(
                    (values[m | bit] - v) / (k * comb(k - 1, m.bit_count()))
                    for m, v in enumerate(values)
                    if not m & bit
                )
                assert part["value"] == pytest.approx(effect, abs=1e-6)
            for method in ["groups", "shapley"]:
                readers, prompt = presentation_trace(
                    data, ["nsfr", task, method, key, "writer"]
                )
                writer = sample[method]["trace"]["writer"]
                assert writer["question"] == prompt
                assert writer["inputs"] == [r["raw"] for r in readers]
                assert writer["raw"]
    red = data["nsfr"]["red-triangle"]["samples"]
    assert red["true/000000"]["masks"] == [9, 18]
    assert red["false/000007"]["values"][-1] > 0.33


def test_minimal_groups_do_not_assume_monotonicity():
    from cxai_demos.object_evidence import minimal_groups

    # A works alone. Adding either B or C prevents Yes, adding both restores it.
    assert minimal_groups([0, 1, 0, 0, 0, 0, 0, 1], 0.33) == [1]


def test_talk_uses_demo_evidence_and_excludes_symbolic_examples():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        from presentation import talk_slides

        page = talk_slides(examples())
    for asset in ["slides.css", "slides.js"]:
        assert (ROOT / "examples/web/talk" / asset).read_text() in page
    assert "{{" not in page
    payload = page.split('<script type="application/json" id="examples">', 1)[1]
    data = json.loads(payload.split("</script>", 1)[0])
    assert "nsfr" not in data
    assert data == {
        "pairs": examples()["pairs"],
        "agents": json.loads((ROOT / "examples/web/talk/agents.json").read_text()),
    }
    pair = data["pairs"]["models"]
    biased, balanced = (
        pair[key]["samples"]["blue-purple"] for key in ("biased", "balanced")
    )
    assert biased["answer"] < 0 < balanced["answer"]
    writer = biased["ice"]["trace"]["writer"]
    assert writer == balanced["ice"]["trace"]["writer"]
    slides = page.split('<script type="application/json"')[0]
    assert writer["inputs"][0] in slides and writer["raw"] in slides


def test_spatial_talk_matches_detector_masks_and_prompt_boundaries(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from record_talk import inputs, OUT
    from serve_explorer import talk_run

    saved = json.loads(OUT.read_text())
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        refs, cases, panels = inputs()
    finally:
        torch.set_num_threads(threads)
    assert panels == saved["panels"]
    assert len(cases) == 8
    for axis, ref in refs.items():
        assert ref["presence"] == [1, 1, 1]
        assert dict(ref, raw=saved["refs"][axis]["raw"]) == saved["refs"][axis]
    for key, case in cases.items():
        row = saved["cases"][key]
        assert row["rule"] == case["rule"]
        assert row["bias"] == case["bias"] == 0
        assert case["size"] == row["size"]
        total = sum(abs(t["value"]) for t in case["terms"])
        for t, old in zip(case["terms"], row["terms"], strict=True):
            assert t["key"] == old["key"]
            assert t["value"] == pytest.approx(old["value"], abs=1e-5)
            torch.testing.assert_close(
                torch.tensor(t["mask"]), torch.tensor(old["mask"]), atol=1e-5, rtol=0
            )
            assert sum(map(sum, t["mask"])) == pytest.approx(abs(t["value"]) / total)
        for mode in ("full", "first") if len(case["terms"]) > 1 else ("full",):
            recorded = row[mode]
            calls = iter([*recorded["readers"], recorded["writer"]])

            def agent(q, inputs):
                expected = next(calls)
                assert q == expected["question"]
                assert list(inputs) == expected["inputs"]
                assert all("prediction:" not in v.lower() for v in inputs)
                return expected["raw"]

            def vision(images, *, prompt):
                ref = next(r for r in saved["refs"].values() if images == [r["image"]])
                assert prompt == ref["question"]
                return ref["raw"]

            assert talk_run(saved, key, mode, agent, vision)["trace"] == recorded
            assert recorded["share"] == pytest.approx(
                1 if mode == "full" else abs(case["terms"][0]["value"]) / total,
                abs=1e-5,
            )
            assert recorded["writer"]["inputs"][1:-1] == [
                r["raw"] for r in recorded["readers"]
            ]
    with pytest.raises(ValueError):
        talk_run(saved, key, "free text", agent)
