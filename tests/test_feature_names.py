"""Reference IDs and name reuse are independent of the explained input."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pretrained.feature_names import assign_features, coordinates, TEXT_PROMPT


def test_sae_naming_distinguishes_layers_and_compact_indices(tmp_path):
    class Calls:
        def language(self, prompt, args):
            assert prompt == TEXT_PROMPT and args == ("[[dog]]\n[[dog]]",)
            return "Pet names"

    result = dict(
        ids=[104, 50, 612, 16],
        names=["Feature 104", "Feature 50", "Feature 612", "Feature 16"],
        r=[0.6, 0.2, 0.8, 0.2],
    )
    refs = tmp_path / "feature-references"
    refs.mkdir()
    (refs / "gpt2-0.json").write_text(json.dumps({"50": {"text": "[[dog]]\n[[dog]]"}}))
    assign_features(tmp_path, ("language", "gpt2", "1", "5"), result, Calls())
    assert "naming" not in result
    assign_features(tmp_path, ("language", "gpt2", "0", "5"), result, Calls())
    assert result["naming"]["names"][1] == "Token ‘dog’ (Feature 50)"
    assert result["names"][1] == "Feature 50"
    assert list(result["naming"]["records"]) == ["1"]


def test_frozen_backbone_channels_only_for_linear_baselines(tmp_path):
    class Calls:
        def vision(self, prompt, image):
            assert image == "three images"
            return "unclear"

    result = dict(names=["Feature 0", "Feature 1"], r=[0, 0.5])
    refs = tmp_path / "feature-references"
    refs.mkdir()
    (refs / "resnet50.json").write_text(json.dumps({"1": {"image": "three images"}}))
    assert coordinates(("imagenet", "resnet50", "terms", "5"), result) == (
        "resnet50",
        {1: 1},
    )
    for model, method in [("lf_cbm", "terms"), ("resnet50", "crp")]:
        assert coordinates(("imagenet", model, method, "5"), result) == (None, {})
    assign_features(tmp_path, ("places365", "ft", "terms", "7"), result, Calls())
    assert result["naming"]["names"] == result["names"]
    assert result["naming"]["records"]["1"]["reply"] == "unclear"


def test_repeated_token_is_an_evidence_label():
    from pretrained.feature_names import repeated_token

    assert repeated_token("on [[ the]]\n[[The]]\nin [[a]]") == "Token ‘the’"
    assert repeated_token("[[a]]\n[[b]]") is None
    assert repeated_token("[[�]]\n[[�]]") is None
    assert repeated_token("[[[Start]]]\n[[[Start]]]") == "Start of passage"
