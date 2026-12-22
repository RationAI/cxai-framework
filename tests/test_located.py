"""The algorithm after observation has no modality, dataset or model input."""

from functools import partial
from pathlib import Path
import json

import pytest

from cxai.agents import Rule, explain_localized, observe_where
from cxai.agents.located import TEXT_WHERE, DIGIT_PROMPT

ROOT = Path(__file__).resolve().parents[1]


def test_common_interface_and_no_prediction_in_observer():
    def run(x, reply, prediction):
        seen = []

        def observe(signal, field):
            seen.append((signal, field))
            return {"observation": reply}

        result = explain_localized(
            Rule(("Score",), 1.0),
            (prediction,),
            list("ABCDE"),
            [0, 0.3, 0.7, 0.1, 0.2],
            [0.9, 0.8, 0.4, 0.4, 0.1],
            [(3,), (-2,), (1,), (1,), (0.5,)],
            lambda i: (x, i),
            observe,
        )
        assert seen == [(x, i) for i in range(4)]
        assert result["selected"] == [0, 1, 2, 3]
        assert "zero reported presence" in result["writer"]["text"]
        assert "0.500" in result["reporter"]["text"]
        assert all(
            "peak" not in " ".join(r["inputs"]).lower() for r in result["readers"]
        )
        return result

    a = run(["different", "signal"], "an item at the left", 4.5)
    b = run(object(), "an item at the left", 4.5)
    assert a == b
    c = run(None, "an item at the right", 4.5)
    assert a["writer"]["text"] != c["writer"]["text"]
    assert a["reporter"] == c["reporter"]
    assert a["writer"] == run(100, "an item at the left", 10)["writer"]


def test_minimum_and_flat_maps_need_no_model():
    observe = partial(observe_where, vision=None, language=None)
    out = explain_localized(
        Rule(("Score",), None),
        (0.4,),
        list("ABC"),
        [0.3] * 3,
        [1, 1, 0],
        [(0.4,), (0.4,), (0.8,)],
        lambda i: (["one", "two"], [i, i]),
        observe,
    )
    assert out["selected"] == [0, 1]
    assert out["writer"]["text"].count("no distinct relevance peak") == 2
    assert "tie" in out["reporter"]["text"]


@pytest.mark.parametrize(
    "reply,valid",
    [
        ("go [to] the [lake]", True),
        ("[to] the [lake]", True),
        ("[to] the", False),
        ("[to] a [lake]", False),
        ("o [to] the [lake]", False),
    ],
)
def test_text_observer_requires_an_exact_span_covering_all_marks(reply, valid):
    def call(prompt, evidence):
        assert prompt == TEXT_WHERE
        assert evidence == ("go [to] the [lake] now",)
        return reply

    result = observe_where(
        "go to the lake now".split(), [0, 1, 0, 1, 0], vision=None, language=call
    )
    assert result["reply"] == reply
    assert result["observation"] == (
        f"The marked text reads “{reply}”."
        if valid
        else "on “to” (token 2) and “lake” (token 4)"
    )


def test_demo_recordings_replay_and_match_reference_arithmetic(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_recordings import replay
    from meeting_agent import lookup, selections
    from meeting_realizations import missing
    from cxai.agents.observation import GRADED_PROMPT, IMAGE_CLAUSE_PROMPT

    html = (ROOT / "docs/index.html").read_text()

    def payload(key):
        return json.loads(
            html.split(f'id="{key}" type="application/json">')[1].split("</script>")[0]
        )

    data = payload("data")
    traces = payload("located-recordings")
    # Previews include every eligible input, even without a saved visual reply.
    assert traces.keys() == {
        "/".join(c)
        for c in selections(data)
        if not missing(c, lookup(data, c), "located", extended=True)
    }
    assert payload("context-recordings").keys() <= traces.keys()
    assert traces == replay(
        data, ROOT / "examples/web/meeting/observations.json", agent="located"
    )
    for key, trace in traces.items():
        expected = lookup(data, key.split("/"))["trace"]
        # The comparison profile can select more terms. Recovery still uses
        # all attributions, and the displayed residual must use this selection.
        for key_name in ("original", "recovered", "rule"):
            assert trace["reporter"][key_name] == expected["reporter"][key_name]
        if trace["selected"] == expected["selected"]:
            assert trace["reporter"]["text"] == expected["reporter"]["text"]
        else:
            from meeting_agent import prepare
            from cxai.agents import report

            _, _, rule, scores, _, _, terms, _ = prepare(
                data, key.split("/"), with_peaks=False
            )
            assert trace["reporter"] == report(
                rule, scores[0], terms, trace["selected"]
            )
        assert trace["pending"] == any(
            r["relevanceView"]["observation"] is None for r in trace["readers"]
        )
        for reader in trace["readers"]:
            v = reader["relevanceView"]
            if "image" in v:
                if key.startswith("digits/"):
                    assert v["prompt"] in (DIGIT_PROMPT, IMAGE_CLAUSE_PROMPT)
                elif key.startswith("vehicles/"):
                    assert v["prompt"] == (
                        f"What part of the drawing is highlighted {v['position']}? "
                        "Ignore faded details. Give the part name in up to three words. "
                        "If uncertain, answer unclear."
                    )
                else:
                    assert v["prompt"] == (
                        IMAGE_CLAUSE_PROMPT
                        if v["encoding"] == "tiles"
                        else GRADED_PROMPT
                    )
                assert "heatmap" in v and "original" in v
                assert ("reply" in v) == (v["observation"] is not None)
            if "text" in v:
                assert v["prompt"] == TEXT_WHERE
            assert len(reader["inputs"]) == 3
            assert "Relevance peak:" not in str(reader["inputs"])


def test_direct_observer_gets_no_location_or_concept_hint():
    import base64
    from io import BytesIO
    from PIL import Image
    from cxai.agents.observation import GRADED_PROMPT

    buf = BytesIO()
    Image.new("RGB", (37, 89), "navy").save(buf, "PNG")
    x = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    for reply in ("Several objects in the middle.", "A description cut off at"):
        seen = []

        def call(prompt, image):
            seen.append(image)
            assert prompt == GRADED_PROMPT
            assert image.startswith("data:image/png;base64,")
            return reply

        view = observe_where(x, [[0, 0, 1], [0, 0.5, 0]], vision=call, language=None)
        assert view["original"] == x
        assert seen == [view["image"]]
        assert view["heatmap"] != view["image"]
        assert view["reply"] == reply
        assert view["observation"] == "at the top right"
        assert view["position"] == view["observation"]


def test_fixed_scale_full_frame_views():
    from base64 import b64decode, b64encode
    from io import BytesIO

    import numpy as np
    from PIL import Image

    from cxai.agents.located import image_evidence

    def decoded(url):
        return np.asarray(Image.open(BytesIO(b64decode(url.split(",")[1]))))

    buf = BytesIO()
    Image.new("RGB", (12, 4), (0, 0, 255)).save(buf, "PNG")
    signal = "data:image/png;base64," + b64encode(buf.getvalue()).decode()
    colors, overlay = map(decoded, image_evidence(signal, np.array([[0, 0.25, 1]])))
    assert colors.shape == (4, 12, 3)
    assert overlay.shape == (64, 192, 3)
    np.testing.assert_array_equal(
        colors[0, ::4], [[0, 0, 0], [255, 0, 0], [255, 255, 0]]
    )
    np.testing.assert_array_equal(
        overlay[0, ::64], [[255, 255, 255], [127, 127, 255], [0, 0, 255]]
    )
    dark_colors, dark = image_evidence(
        signal, np.array([[0, 0.25, 1]]), background="black"
    )
    np.testing.assert_array_equal(decoded(dark_colors), colors)
    np.testing.assert_array_equal(
        decoded(dark)[0, ::64], [[0, 0, 0], [0, 0, 128], [0, 0, 255]]
    )
    # A different maximum cannot change the displayed value of an unchanged cell.
    weak = image_evidence(signal, np.array([[0, 0.25, 0.0625]]))
    for url, full in zip(weak, (colors, overlay), strict=True):
        cut = full.shape[1] * 2 // 3
        np.testing.assert_array_equal(decoded(url)[:, :cut], full[:, :cut])


@pytest.mark.parametrize(
    "field", [[], [[0, 2]], [[-1, 0]], [[0, float("nan")]], [0, 1]]
)
def test_invalid_image_localization_rejected_before_call(field):
    with pytest.raises(ValueError):
        observe_where("image", field, vision=None, language=None)


def test_digit_relevance_recovers_bounded_total(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from meeting_agent import digit_relevance

    totals, fields = digit_relevance(
        {"phi": [0, 8, 6], "by_side": [[0, 8, 3], [0, 0, 3]]}
    )
    np.testing.assert_allclose(fields.sum(axis=(1, 2)), totals)
    assert 0 <= fields.min() <= fields.max() <= 1
    assert fields[2, 0, 0] == fields[2, 0, 1]


def test_full_frame_rendering_respects_units_and_ties():
    from base64 import b64decode, b64encode
    from io import BytesIO

    import numpy as np
    from PIL import Image

    from cxai.agents.located import image_evidence

    def pixels(url):
        return np.asarray(Image.open(BytesIO(b64decode(url.split(",")[1]))))

    # Off-diagonal tied maxima. Neither color can be faded toward the background.
    rgb = np.array(
        [[[0, 164, 50], [255, 0, 0]], [[0, 0, 255], [45, 3, 200]]], dtype=np.uint8
    )
    buf = BytesIO()
    Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST).save(buf, "PNG")
    x = "data:image/png;base64," + b64encode(buf.getvalue()).decode()
    v = np.array([[0, 0.3], [0.3, 0.1]])
    heat, tiles = image_evidence(x, v, encoding="tiles")
    np.testing.assert_array_equal(
        pixels(tiles)[::128, ::128],
        [[[255] * 3, [255, 0, 0]], [[0, 0, 255], [255] * 3]],
    )
    assert heat == image_evidence(x, v)[0]
    # Subdividing each cell into four must not dilute an integrated mass.
    finer = np.repeat(np.repeat(v, 2, 0), 2, 1) / 4
    heat2, graded = image_evidence(x, v, encoding="mass")
    assert heat2 == heat
    assert graded == image_evidence(x, finer, encoding="mass")[1]
    assert graded != image_evidence(x, v / 2, encoding="mass")[1]
    with pytest.raises(ValueError):
        image_evidence(x, v, encoding="unknown")


def test_no_label_filter_and_no_guessed_positions():
    from cxai.agents.located import _visual_phrase, read_observation

    position = "at the top right and bottom left"
    # A bad identification should remain visible. It cannot change the measured positions.
    phrase = _visual_phrase(position, "where two circles appear", tiles=True)
    words = read_observation("Blue triangle", 1, phrase)["description"]
    assert (
        words
        == "The concept “Blue triangle” is most relevant at the top right and bottom left, where two circles appear."
    )
    for reply in (
        "unclear",
        "at the right",
        "where two",
        "The highlighted content is at the left.",
    ):
        assert _visual_phrase(position, reply, tiles=True) == position


def test_default_prose_for_guided_examples():
    html = (ROOT / "docs/index.html").read_text()
    traces = json.loads(
        html.split('id="located-recordings" type="application/json">')[1].split(
            "</script>"
        )[0]
    )
    for key, trace in traces.items():
        text = trace["writer"]["text"]
        assert "The highlighted content" not in text
        assert "” and raises" not in text
        if key.startswith("pairs/"):
            assert not trace["pending"]
            assert "circle" not in text
        if key.startswith("digits/"):
            assert "in the center" not in text
    assert traces["pairs/balanced/ice5/purple"]["writer"]["text"].startswith(
        "The concept “Blue triangle” is most relevant at the top right and bottom left, where two blue triangles appear. It raises the Yes score by 1.592."
    )
    assert (
        "on the right, where two triangles appear"
        in traces["pairs/balanced/ice5/split-orange"]["writer"]["text"]
    )
    assert "on the wheel" in traces["vehicles/parts/ice/x1"]["writer"]["text"]
    for method in ("crp", "mcd"):
        trace = traces[f"vehicles/parts/{method}/x3"]
        wheel, basket = trace["readers"]
        for reader, position, part in (
            (wheel, "bottom left", "wheel"),
            (basket, "middle left", "basket"),
        ):
            view = reader["relevanceView"]
            assert position in view["prompt"]
            assert part not in view["prompt"].lower()
            assert view["reply"].casefold().strip(".") == part
            assert f"at the {position}, on the {part}" in reader["description"]
        assert "on the basket" not in wheel["description"]


def test_dense_photo_keeps_visual_interpretation_separate_from_concept():
    from PIL import Image
    from cxai.agents.located import PHOTO_PROMPT, _png, read_observation

    x = _png(Image.new("RGB", (20, 20), "navy"))
    calls = []

    def vision(prompt, image):
        calls.append((prompt, image))
        return "The peak is on the rock."

    result = observe_where(
        x,
        [[0.1, 0.2], [0.2, 0.3]],
        encoding="mass",
        vision=vision,
        language=None,
    )
    assert calls == [(PHOTO_PROMPT, result["image"])]
    assert result["reply"] == "The peak is on the rock."
    assert result["position"] == "at the bottom right"
    description = read_observation("flight", 0.9, result["observation"])["description"]
    assert "flight" in description and "flight" not in PHOTO_PROMPT
    assert "at the bottom right, apparently on the rock" in description

    for reply in ("unclear", "Unclear.", "", "The peak is on the right photo."):
        view = observe_where(
            x,
            [[0, 0], [0, 0.3]],
            encoding="mass",
            vision=lambda *_: reply,
            language=None,
        )
        assert view["image"] == result["image"]
        assert view["reply"] == reply
        assert view["observation"] == result["position"]


def test_photo_pair_keeps_context_and_marks_all_maxima():
    from base64 import b64decode
    from io import BytesIO
    import numpy as np
    from PIL import Image
    from cxai.agents.located import _photo_evidence, _png

    original = Image.new("RGB", (320, 160), "navy")
    field = np.array([[0.05, 0.3], [0.3, 0.01]])
    url = _photo_evidence(_png(original), field)
    pair = np.asarray(Image.open(BytesIO(b64decode(url.split(",")[1]))))
    np.testing.assert_array_equal(pair[:, :320], np.asarray(original))
    marked = pair[:, -320:]
    np.testing.assert_array_equal(marked[0, 319], [255, 0, 127])
    np.testing.assert_array_equal(marked[159, 0], [255, 0, 127])
    np.testing.assert_array_equal(marked[0, 0], [0, 0, 128])
    np.testing.assert_array_equal(marked[159, 319], [0, 0, 128])
    np.testing.assert_array_equal(marked[40, 240], [0, 0, 128])


def test_slot_observer_cannot_use_concept_or_answer_for_recognition():
    from PIL import Image
    from cxai.agents.located import _png, read_observation

    def vision(prompt, image):
        assert prompt == DIGIT_PROMPT
        return "7"

    result = observe_where(
        _png(Image.new("RGB", (160, 80), "white")),
        [[0, 0.5]],
        encoding="tiles",
        digit_slots=True,
        vision=vision,
        language=None,
    )
    words = read_observation("Digit 2", 1, result["observation"])["description"]
    assert (
        "“Digit 2” is most relevant on the right, where the digit resembles 7." in words
    )


def test_subword_observer_input_and_rejected_quote():
    tokens = [
        "[Start]",
        "Look",
        " at",
        " this",
        " one",
        " now",
        " and",
        " tell",
        " me",
        "!",
    ]

    def quote(prompt, inputs):
        assert inputs == ("at this one now and tell [me]!",)
        return "tell [me]!"

    observed = observe_where(
        tokens, [0] * 8 + [1, 0], subwords=True, vision=None, language=quote
    )
    assert observed["observation"] == "The marked text reads “tell [me]!”."
    invalid = observe_where(
        tokens,
        [0] * 8 + [1, 0],
        subwords=True,
        vision=None,
        language=lambda *_: "another word",
    )
    assert invalid["position"] == invalid["observation"] == "on “me” (token 9)"
