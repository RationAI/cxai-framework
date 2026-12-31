"""Numerical checks on the variable-length token grid and the fixed-reference example."""

import pytest
import torch
from cxai_demos.datasets import text
from cxai_demos.models import text as text_model
from cxai_demos.report import explain
from cxai_demos.text_instances import (
    extend_text_axbench,
    extend_text_cbllm,
    text_axbench,
    text_cbllm,
)

from cxai.components.empirical import optimal_predictions, rmse
from cxai.components.tokens import minmax_scores


@pytest.mark.parametrize("target,expected", [("cup", [4.0, 2.0]), ("pot", [2.0, 4.0])])
def test_auxiliary_branch(target, expected):
    prefixes = text.dataset()
    pair = [prefixes["into"], prefixes["from"]]
    cb = text_cbllm(target)
    cb = extend_text_cbllm(cb)
    raw = torch.stack([cb.predict(x) for x in pair])
    w = torch.stack([cb.representations(x) for x in pair])
    assert raw.tolist() == expected
    assert w.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert rmse(raw, optimal_predictions(w, raw, torch.mean)) == 1.0
    for x in pair:
        out = explain(cb, x)
        assert out["f_A"].item() == out["phi"].sum().item() == 3.0


@pytest.mark.parametrize(
    "factory,extend",
    [(text_cbllm, extend_text_cbllm), (text_axbench, extend_text_axbench)],
)
def test_extension_preserves_raw_operations_and_readouts(factory, extend):
    original = factory()
    method = extend(original)
    for x in text.dataset().values():
        raw = explain(original, x)
        assert "concept_maps" not in raw and "c" not in raw
        assert raw["native_maps"].shape == (len(x), 2)
        torch.testing.assert_close(
            original.alpha_native(raw["native_maps"]), raw["native_scores"]
        )
        out = explain(method, x)
        for key in ("native_maps", "native_scores", "C", "f"):
            torch.testing.assert_close(out[key], raw[key])
        for maps, readout, target in [
            ("concept_maps", method.alpha, "c"),
            ("attribution_maps", method.alpha_attr, "phi"),
            ("relevance_maps", method.alpha_rel, "r"),
        ]:
            torch.testing.assert_close(readout(out[maps]), out[target])
        assert (out["concept_maps"] >= 0).all() and (out["concept_maps"] <= 1).all()


def test_last_peak_and_sequence_evaluation():
    ax, cb = text_axbench(), text_cbllm()
    sequences = text.dataset()
    x = sequences["into"]
    torch.testing.assert_close(cb.native_maps(x), ax.native_maps(x))
    for end in range(1, len(x) + 1):
        torch.testing.assert_close(
            text_model.token_states(x)[:end], text_model.token_states(x[:end])
        )
    assert cb.native_scores(x)[1] == 1
    assert ax.native_scores(x)[1] == ax.native_maps(x)[x.index("tea"), 1] == 2
    raw = torch.stack([ax.native_scores(s) for s in sequences.values()])
    assert minmax_scores(raw).tolist() == [
        [1.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.0],
        [0.0, 0.0],
    ]
    ax = extend_text_axbench(ax)
    out = explain(ax, x)
    torch.testing.assert_close(
        out["attribution_maps"][:-1], torch.zeros_like(out["attribution_maps"][:-1])
    )
    baseline = ax.g(ax.D(torch.zeros_like(out["C"])))
    torch.testing.assert_close(out["phi"].sum() + baseline, out["f_A"])


def test_invalid_prefix_and_cohort():
    with pytest.raises(ValueError, match="nonempty"):
        text_model.token_states(())
    with pytest.raises(ValueError, match="unknown"):
        text_model.token_states(("missing",))
    with pytest.raises(ValueError, match="constant"):
        minmax_scores(torch.ones((2, 1)))


@pytest.mark.parametrize("target", text.TARGETS)
def test_review_text_target_and_reference_length(target):
    from cxai_demos.index import VARIANTS

    cases = {case.id: case for case in VARIANTS}
    for prefix_key, x in text.dataset().items():
        case = cases["axbench"].for_text(target, prefix_key)
        assert case.sample() == x
        torch.testing.assert_close(
            case.make().predict(x), text_model.sequence_model(target)(x)
        )

        case = cases["classifsae"].for_text(target, prefix_key)
        method = case.make()
        method = case.extend(method)
        row = explain(method, x)
        torch.testing.assert_close(row["recovered"], row["f_A"], atol=1e-5, rtol=1e-5)
        assert row["reconstructed"][1].shape == row["z"][1].shape
        if prefix_key == "into":
            expected = 4.3 if target == "cup" else 0.02
            assert row["f"].item() == pytest.approx(expected)
            assert row["phi"][0].item() == pytest.approx(
                1.02 if target == "cup" else -1.02
            )


def test_mlp_sae_recovery_through_layer_norm():
    from cxai_demos.index import VARIANTS

    variant = next(case for case in VARIANTS if case.id == "mlp-sae")
    case = variant.for_text("cup", "from")
    method = case.make()
    method = case.extend(method)
    x = case.sample()
    torch.testing.assert_close(
        method.recover_from_attributions(x), method.induced_predict(x)
    )
