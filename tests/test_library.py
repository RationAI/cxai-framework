"""Public composition API, trained components and structural contracts."""

import math

import pytest
import torch
from cxai_demos.report import explain
from threadpoolctl import threadpool_limits
from torch import nn

from cxai import (
    Decomposition,
    Guarantee,
    Realization,
    completeness,
    decompose,
    evaluate,
    exact_induced_recovery,
    exact_original_recovery,
    token_model,
)
from cxai.components import (
    GAP,
    fit_nmf,
    fit_pca,
    fit_sparse_autoencoder,
    magnitude,
    reference_sum,
    spatial_max,
    spatial_mean,
)
from cxai.components.cluster import Occlusion
from cxai.extensions.recipes import (
    AffineAttribution,
    BlockMap,
    CellContributions,
    FromLocalization,
    Mask,
    PixelRelevance,
    RelevanceFromAttribution,
)
from cxai.methods import ICE, MCD, TCAV


def test_only_established_guarantees_pass_a_boolean_check():
    assert exact_induced_recovery(ICE)
    assert not exact_original_recovery(ICE)  # unknown
    assert not exact_induced_recovery(TCAV)  # unavailable


@pytest.fixture
def images():
    with threadpool_limits(limits=1), torch.random.fork_rng():
        torch.manual_seed(7)
        features = nn.Sequential(nn.Conv2d(3, 5, 1), nn.Softplus()).eval()
        head = nn.Linear(5, 2).eval()
        model = decompose(features, classifier=head, target=1)
        x = torch.rand(12, 3, 5, 4)
        torch.testing.assert_close(
            model(x[0]), head(features(x[:1]).mean((2, 3)))[0, 1]
        )
        yield model, x


def test_fitted_ice_and_two_readouts(images):
    model, x = images
    ice = ICE.fit(model, x[:8], k=2, seed=3, max_iter=1500)
    assert isinstance(ice, Realization)
    before = explain(ice, x[-1])
    assert "c" not in before and "native_scores" in before
    for aggregator in (spatial_max, spatial_mean):
        extended = ice.extend(
            FromLocalization(aggregator, size=(5, 4)),
            RelevanceFromAttribution(magnitude),
            CellContributions(),
            PixelRelevance(),
        )
        result = explain(extended, x[-1])
        for key in before:
            torch.testing.assert_close(result[key], before[key])
        assert result["concept_maps"].shape == (5, 4, 2)
        torch.testing.assert_close(
            result["c"],
            torch.stack([aggregator(m) for m in result["concept_maps"].unbind(-1)]),
        )
        torch.testing.assert_close(result["native_scores"], result["C"].mean((0, 1)))
        torch.testing.assert_close(
            result["attribution_maps"].sum((0, 1)), result["phi"]
        )
        torch.testing.assert_close(result["relevance_maps"].sum((0, 1)), result["r"])
        with pytest.raises(ValueError, match="grid"):
            explain(extended, x[-1, :, :3])
    assert not ice.extended
    errors = evaluate(ice, x[8:])
    assert errors["ARE_f_A"] < 1e-5
    assert errors["ARE_f"] == pytest.approx(errors["FE"], abs=1e-5)


def test_same_dictionary_custom_method(images):
    model, x = images
    ae = fit_nmf(model.latent(x[:8]), 2, max_iter=1500)
    method = Realization(
        model=model,
        autoencoder=ae,
        recipes=(BlockMap(Mask((5, 4))), FromLocalization(spatial_mean)),
        phi=Occlusion(lambda w: model.g(ae.decode(w))),
        rho=lambda a: reference_sum(a, reference=model.g.bias),
    )
    assert method.components()["D"] == ae.decode
    row = explain(method, x[-1])
    torch.testing.assert_close(row["recovered"], row["f_A"])
    # Correct on one input does not establish a theorem about a user-supplied readout.
    assert exact_induced_recovery(method) is Guarantee.UNKNOWN
    assert explain(method.extend(RelevanceFromAttribution(magnitude)), x[-1])[
        "r"
    ].shape == (2,)
    assert "r" not in explain(method, x[-1])


def test_mcd_retains_residual(images):
    model, x = images
    mcd = MCD.fit(model, x[:8], k=2, seed=4, max_cells=80)
    result = explain(mcd, x[9])
    assert result["C"].shape == (5, 4, 5, 3)
    assert result["native_maps"].shape == (5, 4, 3)
    assert "native_scores" not in result
    assert exact_original_recovery(mcd) is Guarantee.GUARANTEED
    assert max(evaluate(mcd, x[8:]).values()) < 1e-4
    with pytest.raises(ValueError, match="one block"):
        mcd.extend(FromLocalization(spatial_max))


def test_tcav_fit_orients_normals(images):
    model, x = images
    labels = [0] * 6 + [1] * 6
    m = TCAV.fit(model, x, labels)
    pos = torch.stack([m.representations(z) for z in x[6:]])
    neg = torch.stack([m.representations(z) for z in x[:6]])
    assert pos.mean() > neg.mean()
    row = explain(m, x[0])
    torch.testing.assert_close(row["r"], (row["native_relevance"] > 0).float())
    assert exact_induced_recovery(m) is Guarantee.UNAVAILABLE
    with pytest.raises(ValueError, match="positive and negative"):
        TCAV.fit(model, x, [1] * len(x))


def test_variable_prefix_and_affine_offset():
    data = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    head = nn.Linear(4, 3)
    model = token_model(lambda tokens: data[tokens], head, target=2)
    prefixes = [torch.arange(2), torch.arange(5)]
    ae = fit_sparse_autoencoder(model.latent(prefixes), 3, steps=10)
    fitted = Realization(
        model=model,
        autoencoder=ae,
        recipes=(
            BlockMap(torch.sigmoid),
            FromLocalization(spatial_max),
            AffineAttribution(),
        ),
    )
    for prefix in prefixes:
        report = explain(fitted, prefix)
        assert report["concept_maps"].shape == (len(prefix), 3)
        torch.testing.assert_close(report["f"], head(data[prefix])[-1, 2])
        torch.testing.assert_close(report["recovered"], report["f_A"])


def test_completeness_and_leakage():
    f = [0, 1, 1, 0]
    assert completeness([1, -1, -1, 1], [1] * 4, f) == pytest.approx(
        {"RCE": 0, "PCE": 0.5, "leakage_bits": 1}
    )
    C = torch.tensor([1.0, 2.0, 3.0, 3.0])
    assert completeness(C, C.sigmoid(), f) == pytest.approx(
        {"RCE": 1 / math.sqrt(8), "PCE": 1 / math.sqrt(8), "leakage_bits": 0}
    )
    assert completeness(C, [1] * 4, f) == pytest.approx(
        {"RCE": 1 / math.sqrt(8), "PCE": 0.5, "leakage_bits": 0.5}
    )
    with pytest.raises(ValueError, match="functions"):
        completeness([1] * 4, [0, 1, 1, 1], f)


def test_equal_errors_can_hide_nonbinary_leakage():
    assert completeness([0, 0, 1, 1], [0] * 4, [0, 0, -1, 1]) == pytest.approx(
        {"RCE": 1 / math.sqrt(2), "PCE": 1 / math.sqrt(2), "leakage_bits": 1}
    )
    assert completeness([0, 1], [0, 0], [2.6, 2.6])["leakage_bits"] == 0


def test_incompatible_components():
    data = torch.randn(4, 3)
    linear = Decomposition(lambda x: x, GAP(torch.ones(3), 0.1))
    ae = fit_pca(data, 2)
    with pytest.raises(ValueError, match="affine head"):
        Realization(
            model=Decomposition(linear.h, lambda z: z.square().sum()),
            autoencoder=ae,
            recipes=(AffineAttribution(),),
        )
    with pytest.raises(ValueError, match="nonnegative"):
        fit_nmf(-torch.ones_like(data), 2)
    with pytest.raises(ValueError, match="scalar presence"):
        Realization(model=linear, autoencoder=ae, sigma=lambda v, i: 4.0).presences(
            data
        )
    with pytest.raises(ValueError, match="disagrees"):
        Realization(model=linear, autoencoder=ae, k=3)
    with pytest.raises(ValueError, match="eval"):
        decompose(nn.Conv2d(3, 2, 1), classifier=nn.Linear(2, 1), target=0)


def test_extension_shares_one_model_pass_per_input(images):
    model, x = images
    ice = ICE.fit(model, x[:8], k=2, seed=3, max_iter=1500)
    extended = ice.extend(RelevanceFromAttribution(magnitude)).extend(
        CellContributions(), PixelRelevance()
    )
    calls = []
    with model.h.module.register_forward_hook(lambda *_: calls.append(1)):
        for count, image in enumerate(x[-2:], start=1):
            explain(extended, image)
            assert len(calls) == count


def test_reuse_an_attribution_without_a_decoder():
    rule = dict(phi=lambda w: w, rho=sum, tau=lambda a: tuple(abs(v) for v in a))
    method = Realization(
        model=Decomposition(tuple, sum),
        k=2,
        pi=lambda z, i: z[i],
        **rule,
    )
    x = (0.25, -0.5)
    result = explain(method, x)
    assert result["recovered"] == result["f"] == -0.25
    assert result["r"] == (0.25, 0.5)
    assert evaluate(method, [x]) == {"ARE_f": 0.0}
    assert exact_induced_recovery(method) is Guarantee.UNAVAILABLE


def test_extension_cannot_shadow_or_overwrite_a_component(images):
    model, x = images
    ice = ICE.fit(model, x[:8], k=2, max_iter=1500)
    occurrence = ice.extend(FromLocalization(spatial_max, size=(5, 4)))
    with pytest.raises(AttributeError):
        occurrence.alpha = spatial_mean
    with pytest.raises(ValueError, match="already specified"):
        occurrence.extend(sigma=lambda v, i: v.mean())
    assert occurrence.alpha is spatial_max
    assert ice.alpha is None


def test_custom_attribution_can_be_evaluated_against_both_predictions():
    method = Realization(
        model=Decomposition(tuple, sum),
        k=1,
        E=lambda z: z[:1],
        D=lambda w: (*w, 0.0),
        phi=lambda w: w,
        rho=sum,
    )
    x = (2.0, 3.0)
    assert not method.extended
    result = explain(method, x)
    assert result["f"] == 5.0
    assert result["recovered"] == result["f_A"] == 2.0
    errors = evaluate(method, [x])
    assert errors["ARE_f"] == 3.0
    assert errors["ARE_f_A"] == 0.0


def test_exact_ray_does_not_create_phantom_pedals():
    from cxai_demos.vehicle_instances import vehicle_ice, vehicles

    from cxai.components import NMF

    ice = vehicle_ice(0, exact_rays=True)
    rows = [explain(ice, x) for x in vehicles.dataset().values()]
    assert [row["concept_maps"][..., 1].sum() for row in rows] == [58, 58, 58, 0]
    dictionary = NMF(torch.eye(2, dtype=torch.float64), exact_rays=True)
    z = torch.tensor([1.0, 1e-14], dtype=torch.float64)
    assert dictionary.encode(z)[1] > 0


def test_realization_has_one_encoder():
    model = Decomposition(tuple, sum)

    def reversed_probe(z, i):
        return z[1 - i]

    x = (0.2, 0.8)
    joint = Realization(model=model, k=2, E=tuple)
    probes = Realization(model=model, k=2, pi=reversed_probe)
    for realization in (joint, probes):
        assert tuple(
            realization.C_i(x, i) for i in range(2)
        ) == realization.representations(x)
    with pytest.raises(ValueError, match="either E or pi"):
        Realization(model=model, k=2, E=tuple, pi=reversed_probe)
    with pytest.raises(ValueError, match="either E or pi"):
        joint.extend(pi=reversed_probe)
    with pytest.raises(ValueError, match="either E or pi"):
        probes.extend(E=tuple)
    with pytest.raises(ValueError, match="already determines"):
        Realization(
            model=model, autoencoder=fit_pca([torch.eye(2)], 2), pi=reversed_probe
        )
    with pytest.raises(ValueError, match="block"):
        Realization(model=model, k=1, E=tuple).C_i(x, 0)
