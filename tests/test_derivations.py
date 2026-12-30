"""Class declarations and direct constructions must have the same semantics."""

from functools import partial

import pytest
import torch
from cxai_demos.index import VARIANTS as cases
from cxai_demos.variants import (
    VARIANTS,
    AffineCRAFT,
    AttributedCRAFT,
    BoundedICE,
    ExtendedICE,
    ICECoverage,
    ICEOccurrence,
    LimitingDCR,
    MCDPresence,
    SoftTCAV,
)

from cxai import (
    Realization,
    applicable_extensions,
    applicable_modifications,
    explain,
    fit,
    guarantees,
    specification,
)
from cxai.catalogue import (
    GAP,
    AffineHead,
    AffineProbes,
    Layer,
    ReferenceSum,
    Subspaces,
    Suffix,
    magnitude,
    spatial_max,
    spatial_mean,
)
from cxai.catalogue.detectors import RuleGate
from cxai.catalogue.model import reference_sum
from cxai.catalogue.rules import minimum_indicator
from cxai.constructions import (
    AffineAttribution,
    AffineTerms,
    CellContributions,
    FitProbeDecoder,
    FixedScaleNorm,
    FromLocalization,
    RelevanceFromAttribution,
    RescaleNativeActivation,
    SigmoidActivation,
)
from cxai.methods import CRAFT, DCR, ICE, MCD, TCAV
from cxai.review import assess
from cxai.review.specifications import declared_methods
from cxai.study import measure


@pytest.mark.parametrize("cls", VARIANTS)
def test_declaration_matches_direct_construction(cls):
    case = next(c for c in cases if c.id == cls._base_spec.key)
    base, x = case.make(), case.sample()
    original = explain(base, x)
    named = cls.from_realization(base)
    assert type(named) is cls
    assert named.h is base.h
    assert named.g is (base.g.head if issubclass(cls, AffineCRAFT) else base.g)
    assert named.model.g is named.g
    assert specification(cls) is cls.specification
    from cxai_demos.datasets.vehicles import IMAGE_SIZE

    coverage = FromLocalization(spatial_mean, size=IMAGE_SIZE)
    direct = {
        ICECoverage: lambda: base.extend(coverage),
        ICEOccurrence: lambda: base.extend(
            FromLocalization(spatial_max, size=IMAGE_SIZE)
        ),
        ExtendedICE: lambda: base.extend(
            coverage, RelevanceFromAttribution(magnitude), CellContributions()
        ),
        BoundedICE: lambda: base.extend(RescaleNativeActivation()),
        MCDPresence: lambda: base.extend(
            FixedScaleNorm(size=IMAGE_SIZE, scale=0.5), FromLocalization(spatial_max)
        ),
        SoftTCAV: lambda: base.modify(SigmoidActivation()),
        AffineCRAFT: lambda: base,
        AttributedCRAFT: lambda: base.extend(AffineAttribution()),
        LimitingDCR: lambda: base.modify(RelevanceFromAttribution(minimum_indicator)),
    }[cls]()
    cls.specification.validate(direct)
    torch.testing.assert_close(explain(named, x), explain(direct, x))
    torch.testing.assert_close(explain(base, x), original)
    samples = [("held-out", x)]
    assert measure(named, samples, predict=base.predict) == measure(
        direct, samples, predict=base.predict
    )
    assert guarantees(cls)["rule"] == guarantees(direct)["rule"]
    for key in (
        "exact_reconstruction",
        "exact_induced_recovery",
        "exact_original_recovery",
    ):
        assert guarantees(cls)[key] == guarantees(named)[key] == guarantees(direct)[key]


def test_fitting_and_reusing_an_intermediate_class():
    base = next(c for c in cases if c.id == "ice").make()
    sample = next(c for c in cases if c.id == "ice").sample()
    named = ExtendedICE(base.h, base.g, dictionary=base.dictionary)
    coverage = ICECoverage.from_realization(base)
    fields = FromLocalization(spatial_mean, size=ICECoverage.sigma.display.size).bind(
        base
    )
    assert set(fields) == {"sigma", "alpha"}
    torch.testing.assert_close(
        explain(base.extend(**fields), sample), explain(coverage, sample)
    )
    assert base.sigma is None and base.alpha is None
    assert coverage.inventory()["sigma_native"].operation is base.sigma_native
    assert (
        assess(ICECoverage).score_from_map
        == assess(coverage).score_from_map
        == "counterexample"
    )
    branch = ExtendedICE.from_realization(coverage)
    assert branch.dictionary is base.dictionary
    torch.testing.assert_close(explain(named, sample), explain(branch, sample))
    torch.testing.assert_close(branch.native_scores(sample), base.native_scores(sample))
    torch.testing.assert_close(
        branch.attribution_localization(sample).sum((0, 1)), branch.attributions(sample)
    )
    assert "activation-from-map" not in applicable_extensions(coverage)
    with pytest.raises(TypeError):
        LimitingDCR.from_realization(base)


def test_recovery_requires_the_fitted_bias():
    ice = next(c for c in cases if c.id == "ice").make()
    mismatched = Realization(
        model=ice.model,
        autoencoder=ice.dictionary,
        phi=ice.phi,
        rho=partial(reference_sum, reference=ice.g.bias + 1),
    )
    assert guarantees(ice)["exact_induced_recovery"] == "guaranteed"
    assert guarantees(mismatched)["exact_induced_recovery"] == "unknown"


def test_craft_head_restriction_and_extension():
    from cxai import Decomposition

    model = Decomposition(lambda x: x, GAP(torch.tensor([2.0, -1.0]), 0.3))
    crops = [
        torch.eye(2).reshape(1, 2, 2),
        torch.ones(1, 2, 2),
        torch.tensor([[[1.0, 0.0]]]),
    ]
    method = fit(AttributedCRAFT, model, crops, k=1)
    assert type(method) is AttributedCRAFT
    assert guarantees(CRAFT)["condition"] == "affine-head"
    assert guarantees(AffineCRAFT)["exact_induced_recovery"] == "unavailable"
    assert "affine-attribution" in applicable_extensions(AffineCRAFT)
    assert guarantees(AttributedCRAFT)["exact_induced_recovery"] == "guaranteed"
    assert guarantees(method)["exact_original_recovery"] == "unknown"
    for x in crops:
        torch.testing.assert_close(
            method.induced_predict(x), method.recover_from_attributions(x)
        )
    plain = CRAFT(
        model.h, Suffix(AffineHead(model.g.weight, model.g.bias)), method.dictionary
    )
    assert "affine-attribution" in applicable_extensions(plain)
    assert plain.phi is None
    assert assess(plain.extend(RescaleNativeActivation())).presence == "="
    nonlinear = CRAFT(model.h, Suffix(lambda z: z.square().sum()), method.dictionary)
    assert "affine-attribution" not in applicable_extensions(nonlinear)
    with pytest.raises(ValueError, match="affine head"):
        nonlinear.extend(AffineAttribution())
    with pytest.raises(ValueError, match="AffineHead"):
        AttributedCRAFT.from_realization(nonlinear)
    with pytest.raises(ValueError, match="affine head"):

        class Invalid(CRAFT):
            phi = AffineTerms(CRAFT.g, CRAFT.D)


def test_dcr_only_changes_explanation_and_keeps_all_ties():
    x = torch.tensor([[0.6, 0.6, 0.7]])
    gate = RuleGate(
        lambda w: torch.ones_like(w[-1]), lambda w: torch.full_like(w[-1], 0.5)
    )
    dcr = DCR(Layer(lambda x: x), 3, gate)
    change = RelevanceFromAttribution(minimum_indicator)
    assert "minimum-indicator" in applicable_modifications(DCR)
    assert "minimum-indicator" not in applicable_extensions(DCR)
    with pytest.raises(ValueError, match="modify"):
        dcr.extend(change)
    with pytest.raises(ValueError, match="matching tau"):

        class Invalid(DCR):
            r = change

    modified = dcr.modify(change)
    assert type(modified) is Realization
    torch.testing.assert_close(modified.relevances(x), x.new_tensor([1, 1, 0]))
    torch.testing.assert_close(dcr.relevances(x), x.new_full((3,), 0.5))
    torch.testing.assert_close(modified.predict(x), dcr.predict(x))
    torch.testing.assert_close(modified.attributions(x), dcr.attributions(x))
    assert guarantees(modified)["exact_original_recovery"] == "guaranteed"


def test_mcd_fixed_scale_is_blockwise():
    m = MCD(
        Layer(lambda x: x), GAP(torch.ones(2), 0.0), Subspaces([torch.eye(2)[:, :1]])
    )
    with pytest.raises(ValueError, match="one block"):
        m.extend(FromLocalization(spatial_max))
    with pytest.raises(ValueError, match="positive"):
        FixedScaleNorm((1, 1), 0.0)
    ext = m.extend(FixedScaleNorm((1, 1), scale=0.5), FromLocalization(spatial_max))
    assert assess(ext).block_map == "direct"
    for y, ratio in [(0.0, 1.0), (4.0, 0.6)]:
        x = torch.tensor([[[3.0, y]]])
        assert ext.native_maps(x)[0, 0, 0].item() == pytest.approx(ratio)
        assert ext.presences(x)[0].item() == pytest.approx(6 / 7)
        torch.testing.assert_close(ext.presences(x), ext.concept_localizations(x)[0, 0])
    assert m.sigma is None


def test_tcav_calibration_is_independent_of_activation():
    states = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    m = TCAV(
        Layer(lambda z: z),
        Suffix(AffineHead(torch.ones(2), 0.5)),
        AffineProbes(states[1:2], torch.zeros(1)),
    )
    decoder = FitProbeDecoder(states)
    extended = m.extend(decoder)
    assert guarantees(extended)["exact_reconstruction"] == "unknown"
    attributed = extended.extend(AffineAttribution())
    assert guarantees(attributed)["exact_induced_recovery"] == "guaranteed"
    assert guarantees(attributed)["exact_original_recovery"] == "unknown"
    assert m.D is None
    soft = m.modify(SigmoidActivation())
    for z in states:
        torch.testing.assert_close(
            attributed.induced_predict(z), attributed.recover_from_attributions(z)
        )
        torch.testing.assert_close(extended.representations(z), m.representations(z))
        torch.testing.assert_close(soft.presences(z), m.representations(z).sigmoid())
        torch.testing.assert_close(soft.relevances(z), m.relevances(z))
    assert assess(SoftTCAV).presence == "="
    assert assess(TCAV).presence == "y"
    with pytest.raises(ValueError, match="latent dimension"):
        m.extend(FitProbeDecoder(torch.ones(1, 3)))
    with pytest.raises(ValueError, match="extend"):
        m.modify(decoder)
    with pytest.raises(ValueError, match="modify"):
        m.extend(SigmoidActivation())
    with pytest.raises(ValueError, match="margins"):

        class Invalid(ICE):
            sigma = SigmoidActivation()


def test_direct_component_assignment_is_explicit_and_preserves_native_score():
    case = next(c for c in cases if c.id == "ice")
    ice, x = case.make(), case.sample()
    assert ice.sigma is None and ice.sigma_native is not None

    def occurrence(v, i):
        return v.max().gt(0).to(v)

    extended = ice.extend(sigma=occurrence, alpha=spatial_max)
    assert extended.sigma is occurrence and extended.alpha is spatial_max
    assert ice.sigma is ice.alpha is None
    assert extended.sigma_native is ice.sigma_native
    assert extended.components()["sigma_native"] is ice.sigma_native
    torch.testing.assert_close(extended.native_scores(x), ice.native_scores(x))
    torch.testing.assert_close(
        extended.presences(x), ice.representations(x).amax((0, 1)).gt(0).to(x)
    )
    with pytest.raises(ValueError, match="already specified"):
        extended.extend(sigma=occurrence)
    with pytest.raises(ValueError, match="already specified"):
        ice.extend(sigma_native=occurrence)
    with pytest.raises(ValueError, match="unknown"):
        ice.extend(sigam=occurrence)
    with pytest.raises(ValueError, match="fixed"):
        ice.extend(g=sum)
    changed = extended.modify(sigma=lambda v, i: v.new_zeros(()))
    assert changed.presences(x).count_nonzero() == 0
    assert extended.sigma is occurrence


def test_native_relevance_stays_separate_from_a_decoded_readout():
    from cxai import localization_errors

    case = next(c for c in cases if c.id == "dn-cbm")
    realization = case.extend(case.make())
    x = case.sample()
    row = explain(realization, x)
    assert "r" not in row
    assert "native_relevance" in row
    torch.testing.assert_close(row["r_dec"], realization.tau(row["phi"]))
    assert localization_errors(realization, [x])["checked"]["tau"] == 1


def test_declaration_tracks_the_actual_dictionary_and_reference():
    """Equal catalogue entries do not imply shared parameters."""
    from cxai import Parameter
    from cxai.catalogue import NMF
    from cxai.catalogue.spatial import MeanContribution

    class SeparateTerms(Realization):
        h = Parameter(Layer)
        g = Parameter(GAP)
        dictionary = Parameter(NMF)
        other = Parameter(NMF)
        k = dictionary.k
        E = dictionary.encode
        D = dictionary.decode
        phi = MeanContribution(other.U, g)
        rho = ReferenceSum(g.bias)

    for slot in ("g", "A", "Ei", "Phi", "rho"):
        assert specification(SeparateTerms).operation(slot) == specification(
            ICE
        ).operation(slot)
    assert guarantees(SeparateTerms)["exact_induced_recovery"] == "unknown"
    assert guarantees(ICE)["exact_induced_recovery"] == "guaranteed"

    dictionary = NMF(torch.eye(2))
    head = GAP(torch.ones(2), 0.1)
    different = SeparateTerms(
        Layer(lambda x: x), head, dictionary, NMF(2 * torch.eye(2))
    )
    same = SeparateTerms(Layer(lambda x: x), head, dictionary, dictionary)
    x = torch.ones(1, 1, 2)
    assert guarantees(different)["exact_induced_recovery"] == "unknown"
    assert different.recover_from_attributions(x) != different.induced_predict(x)
    assert guarantees(same)["exact_induced_recovery"] == "guaranteed"
    torch.testing.assert_close(
        same.recover_from_attributions(x), same.induced_predict(x)
    )


def test_a_fixed_zero_reference_does_not_cover_arbitrary_bias():
    from cxai import Parameter
    from cxai.catalogue import NMF
    from cxai.catalogue.spatial import MeanContribution

    class NoBias(Realization):
        h = Parameter(Layer)
        g = Parameter(GAP)
        dictionary = Parameter(NMF)
        k = dictionary.k
        E = dictionary.encode
        D = dictionary.decode
        phi = MeanContribution(dictionary.U, g)
        rho = ReferenceSum(0)

    assert guarantees(NoBias)["exact_induced_recovery"] == "unknown"
    with pytest.raises(TypeError, match="override"):

        class Invalid(ICE):
            rho = ReferenceSum(0)


def test_two_gates_do_not_certify_the_dcr_minimum():
    from cxai import Parameter
    from cxai.catalogue.channels import identity
    from cxai.catalogue.rules import Minimum

    class TwoRules(Realization):
        h = Parameter(Layer)
        k = Parameter(int)
        first = Parameter(RuleGate)
        second = Parameter(RuleGate)
        g = first.predict
        E = D = identity
        phi = second.literals
        rho = Minimum()

    assert guarantees(TwoRules)["exact_original_recovery"] == "unknown"
    assert guarantees(DCR)["exact_original_recovery"] == "guaranteed"


@pytest.mark.parametrize("cls", [ICE, MCD])
def test_shared_terms_are_built_once(cls):
    fitted = next(c for c in cases if c.id == specification(cls).key).make()
    assert fitted.r_native.apply is fitted.phi
    assert fitted.pi.__self__ is fitted.E.__self__ is fitted.dictionary
    assert fitted.g is fitted.model.g
    assert fitted.h is fitted.model.h


@pytest.mark.parametrize("cls", [ICE, MCD, CRAFT, DCR, TCAV])
def test_probe_and_joint_representation_agree(cls):
    case = next(c for c in cases if c.id == specification(cls).key)
    fitted, x = case.make(), case.sample()
    z = fitted.latent(x)
    blocks = fitted.representations_from_state(z)
    assert (fitted.E is None) == (cls is TCAV)
    for i in range(fitted.k):
        torch.testing.assert_close(fitted.pi(z, i), blocks[..., i])


def test_explicit_constructor_rejects_untyped_inputs():
    from cxai import Parameter
    from cxai.catalogue import NMF

    head = GAP(torch.ones(2), 0.1)
    with pytest.raises(TypeError, match="h requires Layer"):
        ICE(lambda x: x, head, NMF(torch.eye(2)))
    with pytest.raises(TypeError, match="dictionary requires NMF"):
        ICE(Layer(lambda x: x), head, torch.eye(2))
    with pytest.raises(TypeError, match="either E or pi"):

        class Redundant(Realization):
            dictionary = Parameter(NMF)
            pi = dictionary.probe
            E = dictionary.encode


@pytest.mark.parametrize("cls", declared_methods())
def test_reporting_metadata_is_separate_from_guarantees(cls, monkeypatch):
    from cxai.review.specifications import reviewed

    row = reviewed(cls)
    assert row.source.startswith(("https://", "http://")) and row.family
    assert row.components and all((row.X, row.Y, row.Z, row.Vi))
    assert assess(row) == assess(cls)
    assert not hasattr(cls, "paper")
    assert not cls.specification.source and not cls.specification.family
    monkeypatch.setattr(cls, "__doc__", None)
    assert assess(row) == assess(cls)
    with pytest.raises(ValueError, match="docstring"):
        reviewed(cls)


def test_declared_affine_terms_share_the_head_decoder_and_offset():
    import inspect

    assert inspect.signature(AttributedCRAFT).parameters["g"].annotation is AffineHead
    base = next(case for case in cases if case.id == "craft").make()
    fitted = AttributedCRAFT(base.features, base.g.head, base.dictionary)
    assert fitted.phi.head is fitted.g is base.g.head
    assert fitted.phi.decoder is fitted.D
    assert fitted.rho.reference == fitted.g.bias
    assert type(base.g) is Suffix

    class WrongOffset(AffineCRAFT):
        phi = AffineTerms(AffineCRAFT.g, CRAFT.D)
        rho = ReferenceSum(0)

    assert guarantees(WrongOffset)["exact_induced_recovery"] == "unknown"
