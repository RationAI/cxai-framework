"""Names are derived from reference examples without altering a realization."""

import pytest
import torch
from cxai_demos.datasets import vehicles
from cxai_demos.vehicle_instances import extend_vehicle_ice, vehicle_ice

from cxai.agents import name_concepts, verbalize
from cxai.agents.exemplars import Example, localized_crop


def test_presence_and_attribution_select_different_vehicle_blocks():
    refs = vehicles.dataset()
    bicycle = extend_vehicle_ice(vehicle_ice(0))
    motorcycle = extend_vehicle_ice(vehicle_ice(1))
    calls = []

    def name(examples):
        calls.append(examples)
        return "Part."

    detected = name_concepts(bicycle, refs, name)
    assert [len(block.examples) for block in detected] == [3, 3, 3]
    assert len(calls) == 3
    supporting = name_concepts(bicycle, refs, name, route="attribution")
    assert [block.label for block in supporting] == ["Part.", None, None]
    assert len(calls) == 4
    other = name_concepts(motorcycle, refs, name, route="attribution")
    assert [block.label for block in other] == ["Part.", None, "Part."]
    assert len(calls) == 6

    def source(names):
        return verbalize(bicycle, refs["x3"], names=names, target="Bicycle")["source"]

    original, renamed = source(vehicles.CONCEPTS), source(detected)
    assert original["names"] != renamed["names"]
    for key, group in original["groups"].items():
        for i, (before, after) in enumerate(
            zip(group, renamed["groups"][key], strict=True)
        ):
            assert before["value"] == after["value"]
            assert renamed["names"][i] == f"Block {i+1} “Part”"


class SignedMethod:
    k = 1
    phi = ell_attr = True

    def attributions(self, x):
        return torch.tensor([x])

    def attribution_localization(self, x):
        return torch.tensor([[-2.0], [4.0]])


def test_signed_references_keep_a_single_direction_and_matching_locations():
    refs = dict(a=3, b=-4, c=-2, d=0)

    def select(top_k):
        (block,) = name_concepts(
            SignedMethod(), refs, lambda _: "X", route="attribution", top_k=top_k
        )
        return [(e.key, e.weights.tolist()) for e in block.examples]

    assert select(2) == [("b", [2, 0]), ("c", [2, 0])]
    assert select(1) == [("b", [2, 0])]
    refs["a"] = 4
    assert select(1) == [("a", [0, 4])]


@pytest.mark.parametrize("route", ["presence", "attribution"])
def test_original_ice_lacks_required_pair(route):
    with pytest.raises(ValueError, match="requires"):
        name_concepts(vehicle_ice(0), vehicles.dataset(), lambda _: "X", route=route)


def test_crop_keeps_the_peak_and_clips_at_the_image_boundary():
    image = torch.zeros(8, 8, 3)
    weights = torch.zeros(8, 8)
    weights[0, 0] = 1
    example = Example("corner", 1, weights)
    crop = localized_crop(image, example)
    assert crop.shape == (3, 3, 3)
    assert crop[0, 0].eq(0).all()
    assert crop[-1, -1].eq(0.75).all()
    with pytest.raises(ValueError, match="aligned"):
        localized_crop(image[:2], example)


def test_distinct_photo_references_are_named_independently():
    from cxai_demos.visual_naming import image_data, photo_observations

    left = torch.zeros(8, 8, 3)
    right = torch.ones_like(left)
    panel = image_data(torch.cat((left, right), dim=1))
    block = dict(panel=panel, references=[["a", 0.9], ["b", 0.7]])
    calls = []

    def ask(tile):
        calls.append(tile)
        return ("Tower.", "Flower.")[len(calls) - 1]

    assert photo_observations(block, ask) == ("Tower / Flower", ["Tower.", "Flower."])
    assert calls == [image_data(left), image_data(right)]


def test_vehicle_mcd_keeps_the_basket_that_ice_discards():
    from cxai_demos.image_review import mcd
    from cxai_demos.report import explain
    from cxai_demos.review_extensions import extended

    for target in (0, 1):
        ice = vehicle_ice(target)
        original = mcd(target)
        full = extended("mcd", original)
        for key, x in vehicles.dataset().items():
            report = explain(full, x)
            torch.testing.assert_close(report["f"], ice.predict(x))
            torch.testing.assert_close(report["phi"][:3], ice.attributions(x))
            assert report["phi"][-1] == (2 if target == 0 and key == "x3" else 0)
            torch.testing.assert_close(report["recovered"], report["f"])
            torch.testing.assert_close(
                report["attribution_maps"].sum((0, 1)), report["phi"]
            )


def test_six_crop_consensus_does_not_invent_a_color_shape_pair():
    from cxai_demos.visual_naming import shape_consensus

    assert shape_consensus([]) is None
    assert shape_consensus(["blue circle"] * 3 + ["red square"] * 3) == "mixed shapes"
    assert (
        shape_consensus(["Blue, triangle"] * 4 + ["orange diamond"] * 2)
        == "blue triangle"
    )
    assert shape_consensus(["red circle"] * 3 + ["red square"] * 3) == "red shapes"
    # Separate majorities for red and circle, but only two red circles.
    assert shape_consensus(["red circle", "red square", "blue circle"] * 2) == "circle"
    assert (
        shape_consensus(["red circle", "unclear", "circle or square"]) == "mixed shapes"
    )


def test_representative_crops_match_the_recorded_independent_calls():
    import json
    from pathlib import Path

    from cxai_demos.visual_naming import photo_observations, shape_consensus

    file = Path(__file__).resolve().parents[1] / "examples/web/representatives.json"
    runs = json.loads(file.read_text())
    assert set(runs) == {"mcd", "ice", "ace", "craft"}
    for blocks in runs.values():
        for b in blocks:
            layouts = [(int(key[3:]) - 1) // 2 for key, _ in b["references"]]
            assert len(set(layouts)) == len(layouts) == 6
            assert b["label"] == shape_consensus(b["observations"])
            seen = []

            def read(crop):
                seen.append(crop)
                return b["observations"][len(seen) - 1]

            _, answers = photo_observations(b, read)
            assert len(seen) == 6 and answers == b["observations"]
