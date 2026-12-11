import math

import pytest
import torch

from cxai.catalogue.definitions import definition_of
from cxai.catalogue.spatial import (
    GAP,
    NMF,
    allocate_relevance,
    capped_sum,
    mask,
    spatial_sum,
    spatial_max,
    spatial_mean,
    transfer,
)
from cxai.datasets.vehicles import DTYPE, dataset
from cxai_demos.vehicle_figure import (
    FIGURE_A,
    FIGURE_MODEL,
    figure_errors,
    figure_explanation,
)
from cxai_demos.vehicle_instances import vehicle_ice
from cxai.extensions.ice import extend_ice
from cxai.variants.ice import ICE


def same(actual, expected):
    torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=actual.dtype))


def test_figure_from_pixels():
    images = dataset()
    rows = [figure_explanation(x) for x in images.values()]
    same(
        torch.stack([v["z"] for v in rows]),
        [[1, 2, 0, 0], [1, 2, 0.5, 0], [1, 2, 0.5, 1], [1, 0, 0.5, 0]],
    )
    same(torch.stack([v["F"] for v in rows]), [[3, 1], [3, 4], [5, 4], [3, 4]])
    same(torch.stack([v["F_A"] for v in rows]), [[3, 1], [3, 4], [3, 4], [3, 4]])
    same(rows[1]["phi"], [[3, 1], [0, 0], [0, 3]])
    same(rows[1]["r"], [0.25, 0, 0.75])
    same(rows[1]["attribution_maps"][2, 0, 0], [1.5, 0.5])
    same(rows[1]["relevance_maps"][2, 2, 0], 0.125)
    for x, row in zip(images.values(), rows):
        same(FIGURE_A.induced(FIGURE_MODEL)(x), row["F_A"])
        same(row["concept_maps"].amax(dim=(0, 1)) >= 1, row["c"].bool())
        same(spatial_sum(row["attribution_maps"]), row["phi"])
        same(capped_sum(row["relevance_maps"]), row["r"])
    # Take the basket pixels from x3 and place them on a previously bareheaded bike.
    edited = images["x1"].clone()
    edited[24:48, :24] = images["x3"][24:48, :24]
    same(FIGURE_MODEL(edited), [5, 1])
    same(FIGURE_A.induced(FIGURE_MODEL)(edited), [3, 1])


def test_empirical_infima():
    errors = figure_errors([figure_explanation(x) for x in dataset().values()])
    assert errors == pytest.approx(
        dict(
            RE=0.5,
            FE_F=1,
            FE_f=0.25,
            RCE_F=math.sqrt(0.5),
            PCE_F=math.sqrt(13 / 6),
            ACE_F=math.sqrt(2 / 3),
            RCE_f=0.25,
            PCE_f=0.25,
            ACE_f=0.25,
            ACE_F_A=0,
        )
    )


@pytest.mark.parametrize("y", [0, 1])
@pytest.mark.parametrize("alpha", [spatial_max, spatial_mean])
def test_ice_and_extension(y, alpha):
    ice = vehicle_ice(y)
    extend_ice(ice, size=(72, 72), alpha=alpha, enabled=False)
    for x in dataset().values():
        ice.extended = False
        original = ice.explain(x)
        ice.extended = True
        result = ice.explain(x)
        assert not {"c", "r", "attribution_maps", "relevance_maps"} & original.keys()
        for key in original:
            same(result[key], original[key])
        same(ice.rho(result["phi"]), result["f_A"])
        same(result["f"], FIGURE_MODEL(x)[y])
        same(result["f_A"], FIGURE_A.induced(FIGURE_MODEL)(x)[y])
        for i in range(3):
            assert ice.sigma(ice.pi(result["z"], i), i) == pytest.approx(
                ice.alpha(ice.ell(x, i))
            )
            same(result["c"][i], ice.alpha(original["concept_maps"][..., i]))
        same(spatial_sum(result["attribution_maps"]), result["phi"])
        same(capped_sum(result["relevance_maps"]), result["r"])
        residual = result["z"] - result["reconstructed"]
        same(result["f"] - result["f_A"], residual.mean(dim=(0, 1)) @ ice.g.weight)
        assert (
            result["f"] - result["f_A"]
        ).abs() <= ice.g.weight.norm() / math.sqrt(math.prod(residual.shape[:2])) * residual.norm() + 1e-10
    x = dataset()["x2"]
    ice.alpha = spatial_mean
    coverage = ice.explain(x)["c"]
    assert torch.all((coverage > 0) & (coverage < 1))
    ice.alpha = spatial_max
    same(ice.explain(x)["c"], [1, 1, 1])


def test_extension_switch_restores_published_ice():
    ice, other = vehicle_ice(0), vehicle_ice(1)
    extend_ice(ice, size=(72, 72), enabled=False)
    x = dataset()["x3"]
    published = ice.inventory()
    before = ice.explain(x)
    added = {slot for slot, entry in published.items() if entry is None}
    assert added == {
        "sigma",
        "alpha",
        "r",
        "tau",
        "ell_attr",
        "alpha_attr",
        "ell_rel",
        "alpha_rel",
    }
    for aggregate, construction in (
        (spatial_mean, "spatial-mean"),
        (spatial_max, "spatial-max"),
    ):
        ice.alpha = aggregate
        ice.extended = True
        assert all(callable(getattr(ice, slot)) for slot in added)
        assert ice.inventory()["alpha"].key == construction
        assert other.sigma is None
        after = ice.explain(x)
        assert after.keys() - before.keys() == {
            "c",
            "r",
            "attribution_maps",
            "relevance_maps",
        }
        ice.extended = False
        assert all(getattr(ice, slot) is None for slot in added)
        assert ice.inventory() == published
        restored = ice.explain(x)
        assert restored.keys() == before.keys()
        for key in before:
            same(restored[key], before[key])


def test_catalogue_definitions_follow_the_selected_operations():
    ice = vehicle_ice(0)
    slots = ice.inventory()
    nmf = ice.E.__self__
    for slot, method in (
        ("pi", nmf.probe),
        ("E", nmf.encode),
        ("D", nmf.decode),
    ):
        assert slots[slot].operation == method
        assert slots[slot].construction.implementation is NMF
    assert slots["ell"].construction is definition_of(mask)

    extend_ice(ice, size=(72, 72))
    for readout, aggregate in (("MAX", spatial_max), ("MEAN", spatial_mean)):
        ice.alpha = aggregate
        entry = ice.inventory()["alpha"]
        assert entry.operation is ice.alpha is aggregate
        assert entry.construction.implementation is aggregate
        assert entry.construction.abbreviation == readout


def test_callable_aggregator_updates_activation_atomically():
    ice = vehicle_ice(0)
    x = dataset()["x3"]
    extend_ice(ice, size=x.shape[:2])
    original_sigma = ice.sigma

    def coverage_squared(field):
        return spatial_mean(field) ** 2

    ice.alpha = coverage_squared
    for i, presence in enumerate(ice.presences(x)):
        same(presence, coverage_squared(ice.ell(x, i)))
    assert ice.inventory()["alpha"].operation is coverage_squared
    assert original_sigma.aggregate is spatial_max
    with pytest.raises(TypeError, match="callable"):
        ice.alpha = "MEAN"
    assert ice.alpha is ice.sigma.aggregate is coverage_squared


def test_nonnegative_fit_and_affine_intercept():
    ice = vehicle_ice(0)
    # The unconstrained coordinates of (0,1) are (-1,1). NNLS gives (0,0.5).
    dictionary = NMF(torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=DTYPE))
    z = torch.tensor([[[0.0, 1.0]]], dtype=DTYPE)
    same(dictionary.encode(z), [[[0, 0.5]]])
    with pytest.raises(ValueError, match="independent"):
        NMF(torch.ones((2, 2), dtype=DTYPE))
    negative = ICE(ice.h, GAP(-ice.g.weight, 2.0), dictionary=ice.phi.dictionary)
    extend_ice(negative, size=(72, 72))
    result = negative.explain(dataset()["x3"])
    same(result["phi"], [-3, 0, 0])
    same(result["f_A"], -1)
    same(negative.rho(result["phi"]), result["f_A"])
    assert (result["attribution_maps"] < 0).any()


def test_catalogue_boundaries():
    a = torch.arange(12, dtype=DTYPE).reshape(2, 3, 2)
    head = GAP(torch.ones(2, dtype=DTYPE), 0.0)
    assert head(a).shape == ()
    with pytest.raises(ValueError, match="feature field"):
        head(a.unsqueeze(0))
    with pytest.raises(ValueError, match="one weight vector"):
        GAP(torch.ones((2, 2), dtype=DTYPE), 0.0)
    same(spatial_sum(transfer(a, (5, 7))), spatial_sum(a))
    with pytest.raises(ValueError, match="surjective"):
        transfer(a, (1, 7))
    same(mask(torch.full((2, 3), 5.0, dtype=DTYPE), (6, 9)), torch.zeros((6, 9)))
    # Midpoint is excluded by ICE's strict threshold.
    same(mask(torch.tensor([[0.0, 0.5, 1.0]]), (1, 3)), [[0, 0, 1]])
    cancelling = torch.tensor([[[1.0]], [[-1.0]]])
    same(allocate_relevance(cancelling, torch.zeros(1)), torch.zeros_like(cancelling))
    with pytest.raises(ValueError, match="nonzero relevance"):
        allocate_relevance(torch.zeros_like(cancelling), torch.ones(1))


def test_inventory_operations_reproduce_explanation():
    x = dataset()["x3"]
    ice = vehicle_ice(0)
    extend_ice(ice, size=x.shape[:2])
    slots = ice.inventory()
    op = {key: entry.operation for key, entry in slots.items()}
    row = ice.explain(x)
    z = op["h"](x)
    w = op["E"](z)
    same(op["g"](op["D"](w)), row["f_A"])
    same(op["tau"](op["phi"](w)), op["r"](x))
    for i in range(3):
        assert op["sigma"](op["pi"](z, i), i) == op["alpha"](op["ell"](x, i))
    same(op["alpha_attr"](op["ell_attr"](x)), op["phi"](w))
    same(op["alpha_rel"](op["ell_rel"](x)), op["r"](x))


def test_empirical_ice_guarantees_for_original_and_induced_scores():
    from cxai.catalogue.empirical import optimal_predictions, rmse

    for y in (0, 1):
        ice = vehicle_ice(y)
        rows = [ice.explain(x) for x in dataset().values()]
        values = {k: torch.stack([row[k] for row in rows]) for k in rows[0]}

        def recovery_error(blocks: torch.Tensor, outputs: torch.Tensor):
            predictions = optimal_predictions(blocks, outputs, lambda v: v.mean(dim=0))
            return rmse(outputs, predictions)

        re = rmse(values["z"], values["reconstructed"])
        fe = rmse(values["f"], values["f_A"])
        rce = recovery_error(values["C"], values["f"])
        ace = recovery_error(values["phi"], values["f"])
        assert rce <= fe + 1e-12
        assert rce <= ace + 1e-12
        assert ace <= fe + 1e-12
        assert recovery_error(values["phi"], values["f_A"]) < 1e-12
        assert fe <= ice.g.weight.norm().item() / math.sqrt(math.prod(values["z"].shape[1:3])) * re + 1e-12


def test_configured_ice_and_shared_operations():
    from cxai.assembly import Method

    x = dataset()["x3"]
    template = vehicle_ice(0)
    calls = []

    def extract(image):
        calls.append(None)
        return template.h(image)

    method = ICE(extract, template.g, dictionary=template.phi.dictionary)
    assert type(method) is ICE and isinstance(method, Method)
    with pytest.raises(ValueError, match="sigma"):
        method.presences(x)
    with pytest.raises(ValueError, match="unspecified"):
        method.relevances(x)

    before = method.inventory()
    with pytest.raises(ValueError, match="install an extension"):
        method.extended = True
    extend_ice(method, size=x.shape[:2])
    explanation = method.explain(x)
    assert len(calls) == 1
    for evaluate, key in (
        (method.predict, "f"),
        (method.representations, "C"),
        (method.reconstruct, "reconstructed"),
        (method.induced_predict, "f_A"),
        (method.attributions, "phi"),
        (method.presences, "c"),
        (method.relevances, "r"),
        (method.concept_localizations, "concept_maps"),
        (method.attribution_localization, "attribution_maps"),
        (method.relevance_localization, "relevance_maps"),
    ):
        same(evaluate(x), explanation[key])
    same(method.recover_from_attributions(x), explanation["f_A"])
    with pytest.raises(ValueError, match="fixed mask alignment"):
        method.presences(x[:36])
    method.extended = False
    assert method.inventory() == before
    with pytest.raises(ValueError, match="feature channels"):
        ICE(extract, template.g, dictionary=torch.eye(2, dtype=DTYPE))


def test_assembly_with_probes_and_no_decoder():
    from cxai.assembly import Method
    from cxai.framework import Decomposition

    # Plain Python functions are sufficient to assemble an executable explanation.
    indexed_calls = []

    def probe(z, i):
        indexed_calls.append(i)
        return z[i]

    method = Method(
        model=Decomposition(tuple, sum),
        k=2,
        pi=probe,
        sigma=lambda v, i: float(v > 0),
    )
    x = (2, 0)
    assert method.explain(x) == {"z": x, "f": 2, "C": x, "c": (1.0, 0.0)}
    assert indexed_calls == [0, 1]
    assert method.autoencoder is None
    with pytest.raises(ValueError, match="D unspecified"):
        method.induced_predict(x)
