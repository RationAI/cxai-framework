"""Regression checks for the exact pixels, observer calls and published explanations."""

from base64 import b64decode, b64encode
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from cxai.agents import localized, observe_and_describe

ROOT = Path(__file__).resolve().parents[1]


def encoded(pixels):
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return "data:image/png;base64," + b64encode(stream.getvalue()).decode()


def decoded(url):
    return np.asarray(Image.open(BytesIO(b64decode(url.split(",")[1]))))


@pytest.mark.parametrize("background", [0, 255])
def test_one_full_frame_with_two_distant_peaks(background):
    pixels = np.full((400, 600, 3), background, dtype=np.uint8)
    pixels[:200, 400:] = [0, 0, 255]
    pixels[200:, :200] = [255, 0, 0]
    pixels[:200, :200] = [0, 160, 0]
    pixels[:, 200:400] = [240, 40, 20]
    signal = encoded(pixels)
    field = np.array([[0, 0.5, 1], [1, 0, 0]])
    seen = []

    def observe(prompt, image):
        seen.append((prompt, image))
        return "unclear"

    result = observe_and_describe(
        "Private concept",
        0.92,
        signal,
        field,
        vision=observe,
        language=None,
        context=True,
    )
    view = result["relevance_view"]
    assert seen == [(view["prompt"], view["image"])]
    assert "Private concept" not in view["prompt"] and "0.92" not in view["prompt"]
    assert view["original"] == signal
    assert not {"views", "regions", "crop"}.intersection(view)
    rendered = decoded(view["image"])
    assert rendered.shape == pixels.shape
    np.testing.assert_array_equal(rendered[:200, 400:], pixels[:200, 400:])
    np.testing.assert_array_equal(rendered[200:, :200], pixels[200:, :200])
    assert np.ptp(rendered[50, 50]) == 0
    np.testing.assert_allclose(
        rendered[50, 250],
        (pixels[50, 250].astype(float) + rendered[350, 250]) / 2,
        atol=1,
    )
    assert localized(signal, field * 0.1, context=True)["image"] == view["image"]
    assert "top right and bottom left" in result["description"]
    assert "unclear" not in result["description"]


def test_context_handles_empty_and_uniform_maps_and_preserves_text():
    for value in (0, 1):
        field = np.full((2, 2), value)
        assert set(localized("unused", field, context=True)) == {"observation"}
    for field in ([], [-1, 2], [np.nan, 2], [[0, np.inf]], [0, 1]):
        with pytest.raises(ValueError):
            localized("unused", field, context=True)
    words = ["One", "two"]
    assert localized(words, [0, 1], clause=True, context=True) == localized(
        words, [0, 1], clause=True
    )


@pytest.fixture(scope="module")
def demo():
    html = (ROOT / "docs/index.html").read_text()

    def payload(key):
        return json.loads(
            html.split(f'id="{key}" type="application/json">')[1].split("</script>")[0]
        )

    return payload("data"), payload("context-recordings"), payload("blind-recordings")


def test_context_replays_exactly_and_keeps_cxai_numbers(demo, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_recordings import replay
    from meeting_agent import lookup

    data, traces, _ = demo
    archive = ROOT / "examples/web/meeting/observations.json"
    assert traces == replay(data, archive, agent="context")
    for path, trace in traces.items():
        expected = lookup(data, path.split("/"))["trace"]
        assert [r["index"] for r in trace["readers"]] == expected["selected"]
        assert [r["value"] for r in trace["writer"]["rows"]] == [
            r["value"] for r in expected["writer"]["rows"]
        ]
        for reader in trace["readers"]:
            view = reader["relevanceView"]
            if "image" in view:
                assert "regions" not in view and "views" not in view
                h, w = decoded(view["image"]).shape[:2]
                oh, ow = decoded(view["original"]).shape[:2]
                assert abs(w / h - ow / oh) <= 1 / h * max(1, ow / oh)


def test_bad_description_stays_in_trace():
    signal = encoded(np.zeros((40, 40, 3), dtype=np.uint8))
    for label, reply in (
        ("Blue triangle pair", "where a circle appears in each region"),
        ("Wheels", "where two small, pixelated icons appear"),
        ("Helmet", "where a single orange rectangle appears"),
        ("Striped jacket", "where a striped animal appears"),
    ):
        result = observe_and_describe(
            label,
            1,
            signal,
            [[0, 1], [1, 0]],
            vision=lambda *_: reply,
            language=None,
            context=True,
        )
        assert result["relevance_view"]["observation"] == reply
        assert (
            result["description"]
            == f"The concept “{label}” is most relevant at the top right and bottom left"
        )


# Expected visual content comes from the test drawings, never the model's label.
@pytest.mark.parametrize(
    "scene, colors, locations",
    [
        ("purple", "blue", "top right and bottom left"),
        ("orange", "blue", "top right and bottom left"),
        ("red-purple", "red", "bottom of the image"),
        ("red-orange", "red", "bottom of the image"),
        ("split-purple", "", "right"),
        ("split-orange", "", "right"),
        ("mixed-orange", "", "left"),
        ("mixed-purple", "", "left"),
    ],
)
def test_actual_kandinsky_observations(demo, scene, colors, locations):
    data, traces, _ = demo
    path = "pairs/balanced/ice5/" + scene
    triangle, diamond = traces[path]["readers"]
    for r in (triangle, diamond):
        view = r["relevanceView"]
        assert view["original"] == data["pairs"]["images"][scene]
        assert "circle" not in view["observation"].lower()
        assert "region" not in r["description"]
    text = triangle["relevanceView"]["observation"].lower()
    assert "two" in text and "triangles" in text and colors in text
    assert locations in triangle["description"]
    assert "diamond" in diamond["relevanceView"]["observation"].lower()
    # Check all four quadrants of the actual observer input independently.
    image = decoded(triangle["relevanceView"]["image"])
    foreground = np.ptp(image, axis=-1) > 0
    h, w = foreground.shape
    occupied = foreground.reshape(2, h // 2, 2, w // 2).any(axis=(1, 3))
    expected = {
        "top right and bottom left": [[0, 1], [1, 0]],
        "bottom of the image": [[0, 0], [1, 1]],
        "left": [[1, 0], [1, 0]],
        "right": [[0, 1], [0, 1]],
    }
    np.testing.assert_array_equal(occupied, expected[locations])


def test_truncated_ice_does_not_invent_a_missing_contribution(demo):
    data, traces, _ = demo
    key = "pairs/balanced/ice3/purple"
    text = traces[key]["writer"]["text"]
    assert "two blue triangles" in text and "1.592" in text
    assert "diamond" not in text and "circle" not in text
    report = data["pairs"]["cases"]["balanced-ice3-purple"]["trace"]["reporter"]
    assert "1.592" in report["text"] and "1.924" in report["text"]


@pytest.mark.parametrize(
    "scene, parts",
    [
        ("x1", ["wheel"]),
        ("x2", ["wheel", "helmet"]),
        ("x3", ["wheel"]),
        ("x4", ["wheel", "helmet"]),
    ],
)
def test_observed_vehicle_parts(demo, scene, parts):
    _, traces, blind = demo
    key = "vehicles/parts/ice/" + scene
    for r, part in zip(traces[key]["readers"], parts, strict=True):
        view = r["relevanceView"]
        assert part in view["observation"].lower()
        assert view["overlay"] == "graded"
    for profile in (traces, blind):
        text = profile[key]["writer"]["text"].lower()
        assert all(part in text for part in parts)
        assert not any(word in text for word in ("icon", "rectangle", "basket"))


@pytest.mark.parametrize("factor", [1, 2, 7, 24])
def test_location_does_not_depend_on_resolution_name_or_object_count(factor):
    from cxai.agents import peak_location

    grid = np.kron([[0, 1], [1, 0]], np.ones((factor, factor)))
    # Refinement multiplies the number of maximum cells, never the number of objects.
    assert peak_location(grid) == "top right and bottom left"
    assert peak_location(np.rot90(grid)) == "top left and bottom right"
    signal = encoded(np.zeros((40, 60, 3), dtype=np.uint8))
    for label in ("Stripe", "People", "Feature 52"):
        result = observe_and_describe(
            label, 1, signal, grid, vision=lambda *_: "unclear", language=None
        )
        assert "top right and bottom left" in result["description"]
        assert (
            "pair" not in result["description"] and "two" not in result["description"]
        )


def test_location_handles_rectangular_maps_ties_and_tokens():
    from cxai.agents import peak_location

    assert peak_location([[0, 4]]) == "right"
    assert peak_location([[0], [4]]) == "bottom of the image"
    assert peak_location([[4, 4, 4], [0, 0, 0]]) == "top of the image"
    assert peak_location([[0, 0, 1], [0, 0, 1]]) == "right"
    assert peak_location([[0, 1, 1, 0, 1], [0, 0, 0, 0, 0]]) == "top of the image"
    assert peak_location(np.ones((11, 6))) == "no location stands out"
    assert (
        peak_location([1, 0, 1], tokens=["a", "b", "a"])
        == "“a” (token 1) and “a” (token 3)"
    )
    with pytest.raises(ValueError):
        peak_location([1, 0], tokens=["a"])
    with pytest.raises(ValueError):
        peak_location([[0, -1]])


def test_overlay_and_object_count_are_independent():
    for field in ([[0, 1], [1, 0]], [[0, 0, 1], [0, 0, 0]]):
        signal = encoded(np.zeros((40, 40, 3), dtype=np.uint8))
        r = observe_and_describe(
            "Feather",
            1,
            signal,
            field,
            vision=lambda *_: "where three feathers appear",
            language=None,
            context=True,
        )
        assert "where three feathers appear" in r["description"]


def test_repeating_rows_and_columns_independently_preserves_peak_words():
    from cxai.agents import peak_location

    rng = np.random.default_rng(42)
    for h, w in [(1, 7), (9, 1), (6, 11), (11, 6), (19, 17)]:
        for _ in range(10):
            field = rng.integers(0, 5, size=(h, w))
            expanded = field.repeat(3, axis=0).repeat(5, axis=1)
            assert peak_location(field) == peak_location(expanded)


def test_name_formatter_never_infers_multiplicity(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_agent import description

    assert description("striped fabric") == "Striped fabric"
    assert description("sail, sail") == "Sail"
    assert description("wood, glass") == description("glass, wood") == "Glass, wood"
