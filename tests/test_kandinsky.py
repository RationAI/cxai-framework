"""Check the scene generator and the packaged concept discovery evaluations."""

import json
from pathlib import Path

import pytest
import torch
from cxai_demos.kandinsky import TARGETS, scenes


def test_scenes_are_balanced_nonoverlapping_and_disjoint():
    seen = set()
    for repeats, seed in [(192, 17), (12, 18), (32, 20)]:
        data = scenes(repeats, seed)
        assert data.masks.sum(1).max() == 1
        assert data.masks.flatten(2).any(2).all()
        assert torch.equal(data.labels.bool(), data.shapes[:, :2] == torch.arange(2))
        _, counts = data.labels.unique(dim=0, return_counts=True)
        assert counts.tolist() == [repeats] * 4
        keys = {m.numpy().tobytes() for m in data.masks}
        assert seen.isdisjoint(keys)
        seen.update(keys)


@pytest.mark.parametrize(
    "filename",
    [
        "kandinsky.json",
        "kandinsky-mcd.json",
        "kandinsky-ace.json",
        "kandinsky-craft.json",
    ],
)
def test_scores_and_exemplars(filename):
    root = Path(__file__).resolve().parents[1]
    result = json.loads((root / "examples/web" / filename).read_text())
    assert set(result["metrics"]) == set(TARGETS)
    names = result["names"]
    k = 4 if filename in ("kandinsky-ace.json", "kandinsky-craft.json") else 5
    for target, metrics in result["metrics"].items():
        assert metrics["test"] == 128
        assert metrics["max_recovery_error"] < 1e-4
        if filename == "kandinsky-mcd.json":
            assert metrics["fidelity_rmse"] < 1e-4
            assert metrics["correct"] == metrics["induced_correct"]
        assert len(names["attribution"][target]) == len(names["presence"]) == k
        for b in names["attribution"][target]:
            assert len({v > 0 for _, v in b["references"]}) == 1


def test_counting_intervention_changes_only_the_diamond():
    from cxai_demos.triangle_count import scenes as counts

    train = counts(640, 51, training=True)
    assert (train.orange == train.labels).sum() == 624
    seen = set()
    for data in (train, counts(80, 52), counts(24, 53), counts(128, 54)):
        assert data.labels.sum() == len(data.images) // 2
        assert data.masks.sum(1).max() == 1
        layouts = {m.numpy().tobytes() for m in data.masks}
        assert seen.isdisjoint(layouts)
        seen.update(layouts)
        if data is train:
            continue
        assert torch.equal(data.labels[::2], data.labels[1::2])
        changes = (data.images[::2] != data.images[1::2]).any(dim=1)
        assert torch.equal(changes, data.masks[::2, 3])
        assert not data.orange[::2].any() and data.orange[1::2].all()


def test_counting_examples_show_measured_decisions_and_full_recovery():
    import base64
    import gzip

    from cxai_demos.triangle_count import TARGET
    from cxai_demos.triangle_count import scenes as counts

    test = counts(128, 54)
    root = Path(__file__).resolve().parents[1]
    result = json.loads((root / "examples/web/triangles.json").read_text())
    stats = result["stats"]
    assert stats["test"] == len(test.labels)
    assert len(stats["examples"]) == 4
    assert result["cases"].keys() == {"ice", "mcd", "ace", "craft", "crp"}
    for method, case in result["cases"].items():
        examples = stats[method]["examples"]
        totals = stats[method]["counts"]
        assert examples.keys() == {key for key, n in totals.items() if n}
        assert set(examples.values()) <= case["samples"].keys()
        assert sum(totals.values()) == stats["test"]
        assert totals["rightSame"] + totals["rightFlip"] == stats["correct"]
        samples = {
            k: json.loads(gzip.decompress(base64.b64decode(v)))
            for k, v in case["samples"].items()
        }
        for k, sample in samples.items():
            i = int(k[1:]) - 1
            assert test.objects(i) == sample["objects"]
            assert sample["count"] == test.counts[i]
            assert sample["twin"] == f"t{(i^1)+1}"
            assert samples[sample["twin"]]["twin"] == k
            original, extended = sample["targets"][TARGET]
            assert original["f"] == extended["f"]
            if k == stats["mcd"]["contrast"]:
                correct = bool(test.labels[i])
                assert (original["f"] > 0) == correct
                if method == "ice":
                    assert (original["recovered"] > 0) != correct
                elif method == "mcd":
                    subtotal = original["bias"] + sum(original["phi"][:-1])
                    assert (subtotal > 0) != correct
            if method == "crp":
                field = extended["attribution_maps"]
                assert field["shape"] == [48, 48, 24]
                maps = torch.frombuffer(
                    bytearray(base64.b64decode(field["float32"])), dtype=torch.float32
                ).reshape(field["shape"])
                torch.testing.assert_close(
                    maps.sum((0, 1)), torch.tensor(extended["phi"])
                )
            if method in ("ace", "craft"):
                assert "phi" not in original and "recovered" not in original
                assert ("f_A" in original) == (method == "craft")
                assert "phi" in extended
            for row in sample["targets"][TARGET]:
                if "phi" not in row:
                    continue
                recovered = row["recovered"]
                assert sum(row["phi"]) + row["bias"] == pytest.approx(
                    recovered, abs=1e-5
                )
                assert abs(row["f_A"] - recovered) < 1e-5
                if method in ("mcd", "crp"):
                    assert abs(row["f"] - recovered) < 1e-5
                if k in examples.values():
                    correct = bool(test.labels[i]) == (row["f"] > 0)
                    same = (recovered > 0) == (row["f"] > 0)
                    kind = ("right" if correct else "wrong") + (
                        "Same" if same else "Flip"
                    )
                    assert examples[kind] == k
                    assert totals[kind] > 0
    assert 0 < stats["switches"] < stats["test"] // 2
    assert stats["mcd"]["rmse"] < 1e-4


def test_crp_conserves_each_channel_with_a_nonzero_classifier_bias():
    from cxai_demos.count_crp import counting_crp
    from cxai_demos.report import explain
    from cxai_demos.triangle_count import network
    from cxai_demos.triangle_count import scenes as counts

    from cxai import decompose

    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(19)
        cnn = network().eval()
        cnn[-1].bias[0] = 0.35
        cut = decompose(cnn[0], classifier=cnn[-1], target=0)
        x = counts(8, 54).images[0]
        _, extended = counting_crp(cut)
        row = explain(extended, x)
        assert row["phi"].shape == (24,)
        torch.testing.assert_close(row["recovered"], cnn(x[None])[0, 0])
        for field, scores in [
            ("native_maps", "native_scores"),
            ("attribution_maps", "phi"),
            ("concept_maps", "c"),
            ("relevance_maps", "r"),
        ]:
            torch.testing.assert_close(
                row[field].sum((0, 1)), row[scores], atol=2e-6, rtol=1e-5
            )


def test_crp_zero_support_fallback_excludes_padding():
    from cxai_demos.count_crp import redistribute

    seed = torch.zeros(1, 1, 3, 3)
    seed[0, 0, 0, 0] = -2
    field = redistribute(
        torch.zeros_like(seed), torch.zeros_like(seed), seed, rgb=False
    )
    assert field.sum() == -2
    assert (field[0, 0, :2, :2] == -0.5).all()
