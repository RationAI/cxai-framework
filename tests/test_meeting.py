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
    assert len(payload(meeting, "slides")) == 10 and not payload(demo, "slides")
    for asset in ["demo.js", "demo.css"]:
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
    assert pairs["biased-cbm-orange"]["score"] > 0
    purple = pairs["biased-cbm-purple"]
    ice = pairs["biased-ice-purple"]
    assert ice["score"] == purple["score"] < 0 < ice["full"]["total"]
    assert purple["full"]["total"] == pytest.approx(purple["score"])
    a, b = (data["words"][key] for key in ["into", "from"])
    assert a["scores"] == [4, 2] and b["scores"] == [2, 4]
    assert a["axbench"]["trace"] == b["axbench"]["trace"]
    assert "pilot" not in a["axbench"] and "pilot" not in data["pairs"]
    for case in pairs.values():
        trace = case["full"]
        text = trace["writer"]["raw"].lower()
        assert "named concept" not in text
        for reader in trace["readers"]:
            assert reader["name"].lower() in text
    for row in (a, b):
        for method in ("axbench", "cbllm-gen", "direction"):
            sums = [sum(t["values"][i] for t in row[method]["blocks"]) for i in [0, 1]]
            assert sums == pytest.approx(
                row["scores"] if method == "direction" else [3, 3]
            )
    assert data["vehicles"]["x3"]["ice"]["recovered"] == 3
    assert data["vehicles"]["x3"]["mcd"]["recovered"] == 5


def test_writer_keeps_the_method_score_separate_from_the_model():
    data = payload((ROOT / "docs/demo.html").read_text(), "data")
    for key, case in data["pairs"]["cases"].items():
        for mode in ("full", "first"):
            if mode not in case:
                continue
            trace = case[mode]
            rule, *reports, accounting = trace["writer"]["inputs"]
            assert rule == case["rule"]
            assert reports == [r["raw"] for r in trace["readers"]]
            assert f"{trace['total']:+.3f}" in accounting
            assert ("Subtotal" in accounting) == (mode == "first")
            if key == "biased-ice-purple":
                assert f"{case['score']:+.3f}" not in accounting


def test_pair_detector_is_sensitive_to_each_triangle():
    pairs = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]
    for color, original in pairs["images"].items():
        checks = pairs["checks"][color]
        assert checks[0]["image"] == original
        assert len({c["image"] for c in checks}) == 3
        assert [c["active"] for c in checks] == [True, False, False]


def test_correct_answer_can_hide_a_diamond_shortcut():
    pairs = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]
    checks = pairs["checks"]
    for key, flips in [("balanced", 0), ("biased", 256)]:
        stats = pairs["stats"][key]
        assert stats["layouts"] == 256 and stats["flips"] == flips
        assert checks["orange"][0]["scores"][key] > 0
        for color in ("orange", "purple"):
            for case in checks[color]:
                yes = case["scores"][key] > 0
                assert yes == (
                    case["matches"] if key == "balanced" else color == "orange"
                )
        row = pairs["cases"][f"{key}-cbm-orange"]
        assert row["score"] == pytest.approx(row["full"]["total"])


def test_ice_omits_the_diamond_but_preserves_the_decision():
    cases = payload((ROOT / "docs/demo.html").read_text(), "data")["pairs"]["cases"]
    cbm, ice = cases["balanced-cbm-purple"], cases["balanced-ice-purple"]
    assert cbm["score"] == ice["score"] > ice["full"]["total"] > 0
    pair, diamond = cbm["terms"]
    assert ice["terms"][0]["key"] == pair["key"] and len(ice["terms"]) == 1
    assert ice["full"]["total"] == pytest.approx(pair["value"])
    assert ice["score"] - ice["full"]["total"] == pytest.approx(diamond["value"])
    assert len(ice["full"]["readers"]) == 1


def test_vehicle_gallery_matches_review_and_scoring_rules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from cxai_demos.index import VARIANTS
    from serve_explorer import vehicle_examples, vehicle_run

    data = vehicle_examples()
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
            if "trace" not in entry:
                trace = vehicle_run(entry, lambda question, inputs: " ".join(inputs))
                assert trace["writer"]["inputs"][1:] == [
                    r["raw"] for r in trace["readers"]
                ]
                assert "prediction" not in trace["writer"]["raw"].lower()
