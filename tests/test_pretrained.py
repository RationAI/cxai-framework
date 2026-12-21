"""Small algebraic checks plus an optional smoke test on installed weights."""

import os
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_removal_preserves_reference_and_interaction_order(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pretrained.language import removal_path

    w = torch.tensor([[2.0, 3.0, 1.0]])

    def head(z):
        return z[0, 0] * z[0, 1] + z[0, 2] + 7

    effects, remainder, path = removal_path(head, w, torch.eye(3), w, limit=2)
    assert [p["feature"] for p in path] == [0, 1]
    assert effects.tolist() == [[6, 0, 0]]
    assert remainder == 8
    assert head(w) == remainder + effects.sum()


def test_no_unrecognized_live_path(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pretrained import Demo

    (tmp_path / "prefixes.json").write_text('[["Test prefix", "word"]]')
    (tmp_path / "sae-12.safetensors").touch()
    demo = Demo(tmp_path)
    assert demo.catalogue["language"]["defaultMethod"] == "12"
    with pytest.raises(ValueError):
        demo.run(dict(choice=["language", "gpt2", "../../other", "0"]))


@pytest.mark.skipif(
    "CXAI_PRETRAINED" not in os.environ, reason="Local checkpoints are optional"
)
def test_live_checkpoints(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pretrained import Demo

    demo = Demo(os.environ["CXAI_PRETRAINED"])
    for dataset, d in demo.catalogue.items():
        for model in d["models"]:
            for method in d["methods"]:
                request = dict(choice=[dataset, model, method, "0"], agent="peaks")
                original = demo.run(dict(request, version="original"))
                result = demo.run(dict(request, version="extended"))
                assert "trace" not in original and "maps" not in original
                assert result["trace"]["writer"]["text"]
                assert result["score"] == pytest.approx(original["score"])
                assert result["recovered"] == pytest.approx(
                    result.get("induced", result["score"]), abs=3e-5
                )
                for i in [r["index"] for r in result["trace"]["readers"]]:
                    field = torch.tensor(result["relevance"][i])
                    assert field.sum().item() == pytest.approx(result["r"][i], abs=1e-5)


@pytest.mark.skipif(
    "CXAI_PRETRAINED" not in os.environ, reason="Local checkpoints are optional"
)
def test_imagenet_logit_switch(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pretrained import Demo

    demo = Demo(os.environ["CXAI_PRETRAINED"])
    d = demo.catalogue.get("imagenet", {})
    if not {"ice", "mcd", "craft", "crp"} <= d.get("methods", {}).keys():
        pytest.skip("Install the ImageNetV2 reference set and zennit")

    def run(method, target=None, version="extended"):
        return demo.run(
            dict(
                choice=["imagenet", "resnet50", method, "0"],
                version=version,
                agent="peaks",
                target=target,
            )
        )

    ref = run("terms", version="original")
    alternate = 281 if ref["winner"] != 281 else 340
    other = run("terms", alternate, "original")
    assert ref["score"] != other["score"]
    for method in ("ice", "mcd", "craft", "crp"):
        a = run(method)
        b = run(method, alternate)
        assert a["target"] == ref["winner"]
        assert b["target"] == alternate
        assert b["answer"] == a["answer"] == ref["answer"]
        assert b["winner_score"] == ref["score"]
        assert b["score"] == other["score"]
        assert b["terms"] != a["terms"]
        assert b["relevance"] != a["relevance"]
        if method != "crp":
            assert b["references"] != a["references"]
        else:
            assert b["conditioned"] != a["conditioned"]
        for result in (a, b):
            assert sum(result["terms"]) + result["baseline"] == pytest.approx(
                result["induced"], abs=3e-5
            )
            if method in ("crp", "mcd"):
                assert result["induced"] == pytest.approx(result["score"], abs=3e-5)
            assert result["exemplars"]
            assert "above-average" not in result["trace"]["writer"]["text"]
    original = run("craft", alternate, "original")
    assert "terms" not in original and "sobol" in original
    for target in (-1, 1000, True, "340"):
        with pytest.raises(ValueError):
            run("ice", target)


def test_naming_only_sees_reference_patches(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pretrained.naming import assign, panel, PROMPT
    from PIL import Image
    from meeting_birds import png

    calls = []

    def name(prompt, image):
        calls.append((prompt, image))
        return "dark lines"

    crops = [png(Image.new("RGB", (9, 9), color)) for color in ("red", "green", "blue")]

    def run(target=30, method="crp", examples=crops):
        result = dict(
            names=["Channel 0", "Channel 1", "Channel 2"],
            target=target,
            method=method,
            score=17.0,
            image="private query",
            exemplars={"1": examples},
        )
        assign(tmp_path, result, name)
        return result

    first = run()
    assert calls == [(PROMPT, panel(crops))]
    assert first["names"][1] == "Channel 1"
    assert first["naming"]["names"] == [
        "Channel 0",
        "Dark lines (Channel 1)",
        "Channel 2",
    ]
    assert run()["naming"] == first["naming"]
    assert len(calls) == 1
    run(target=31)
    run(method="ice")
    run(examples=crops[::-1])
    assert len(calls) == 4
    assert "naming" not in run(examples=crops[:2])
    assert len(calls) == 4


def test_namer_can_abstain_and_preserves_residual(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pretrained.naming import K, assign, label
    from meeting_birds import png
    from PIL import Image

    crops = [png(Image.new("RGB", (8, 8)))] * 3
    result = dict(
        target=17,
        method="mcd",
        names=[f"Subspace {i+1}" for i in range(K)] + ["Residual"],
        exemplars={"0": crops, str(K): crops},
    )
    assign(tmp_path, result, lambda *_: "unclear.")
    assert list(result["naming"]["records"]) == ["0"]
    assert result["names"] == result["naming"]["names"]
    assert label("Too many words to describe a distinct feature") is None


@pytest.mark.skipif(
    "CXAI_PRETRAINED" not in os.environ, reason="Local reference photos are optional"
)
def test_reference_catalogue_matches_fitted_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pretrained.discovery import ARCHIVE, BANK, bank_for
    from pretrained.naming import catalogue, describe
    from pretrained.spatial import bank_exemplars

    root = Path(os.environ["CXAI_PRETRAINED"])
    if not (root / ARCHIVE).exists():
        pytest.skip("Install the ImageNetV2 reference set")
    classes = {int(key.split("/")[1]) for key in catalogue()}
    checked = 0
    for target in classes:
        if not (root / BANK / f"{target}.pt").is_file():
            continue
        bank = bank_for(root, target)
        for method in ("ice", "mcd", "craft"):
            refs = bank_exemplars(root, bank, method)
            records = describe(root, target, method, refs)
            assert len(records) == len(bank[method])
            assert all(row["reviewed"] for row in records.values())
            checked += len(records)
    if not checked:
        pytest.skip("Fit at least one of the demonstration classes")
