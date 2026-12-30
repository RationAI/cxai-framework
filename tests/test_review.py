"""Cross-check the derived claims against independent, frozen review results."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from cxai_demos.index import VARIANTS

from cxai import compare, evaluate, guarantees, specification
from cxai.components.rules import minimum_indicator, rescale_native
from cxai.extensions.recipes import (
    AffineAttribution,
    RelevanceFromAttribution,
    RescaleNativeActivation,
)
from cxai.methods import ICE
from cxai.review import assess, specifications
from paper.notation import coding, marks


def test_reproduce_both_experiments():
    with Path(__file__).with_name("data").joinpath("coding.csv").open() as stream:
        # The archived coding annotated inferred components with a plus sign.
        expected = [
            {k: v.replace("+", "") for k, v in row.items()}
            for row in csv.DictReader(stream)
        ]
    actual = []
    for number, spec in enumerate(specifications(), start=1):
        record = coding(spec, number) | marks(assess(spec))
        record["pi"] = record.pop("Ei")
        actual.append(record)
    assert actual == expected
    results = compare()
    assert len(results) == 39
    assert sum(v.induced for v in results.values()) == 13
    assert sum(v.rule == "transfer" for v in results.values()) == 6
    assert sum(bool(v.condition) for v in results.values()) == 6
    assert sum(v.native for v in results.values()) == 17


@pytest.mark.parametrize("case", VARIANTS, ids=lambda c: c.id)
def test_scope_and_claims_on_example(case):
    m, x = case.make(), case.sample()
    s = specification(type(m))
    assert s.key == case.id
    assert s is type(m).specification
    assert (
        s.implementation == type(m).__module__.split(".")[-1] + "." + type(m).__name__
    )
    assert assess(s) == assess(specification(case.id))
    s.check_inventory(m)
    for i, block in enumerate(m._blocks(x)):
        torch.testing.assert_close(m.C_i(x, i), block)
    a = assess(s)
    proof = guarantees(m)
    assert (proof["exact_reconstruction"] == "guaranteed") == a.exact_state
    assert (proof["exact_induced_recovery"] == "guaranteed") == a.induced
    if a.condition:
        assert guarantees(s)["exact_induced_recovery"] != "guaranteed"
        assert (
            guarantees(s, assuming=a.condition)["exact_induced_recovery"]
            == "guaranteed"
        )
    if a.rule == "transfer":
        extension = m.extend(AffineAttribution())
        assert m.phi is None and extension.phi is not None
        assert guarantees(extension)["exact_original_recovery"] == "guaranteed"
        assert evaluate(extension, [x])["ARE_f"] < 1e-5
    if a.native:
        extension = m.extend(RescaleNativeActivation())
        assert extension.inventory()["sigma"].implementation is rescale_native
        scores = m.native_scores(x)
        torch.testing.assert_close(extension.native_scores(x), scores)
        torch.testing.assert_close(
            extension.presences(x), 0.5 + scores.double().atan() / torch.pi
        )
    if a.rule == "minimum":
        extension = m.modify(RelevanceFromAttribution(minimum_indicator))
        terms = m.attributions(x)
        torch.testing.assert_close(
            extension.relevances(x), (terms == terms.min()).to(terms)
        )


def test_no_certification_by_name_alone():
    ice = specification(ICE)
    assert assess(ice).induced
    assert not assess(
        replace(
            ice,
            components=tuple(
                (name, op) for name, op in ice.components if name != "rho"
            ),
        )
    ).induced
    assert assess(replace(ice, key="unseen")) == assess(ice)
    with pytest.raises(ValueError):
        guarantees(ICE, assuming="affine-head")
    assert assess("ice").block_map == "direct"
    assert assess("ice").score_from_map == "counterexample"
    assert assess("mcd").block_map == "unknown"
    assert assess("mcd").map_construction == "fixed-scale-norm"
    assert assess("crp").score_from_map == "conditional"


def test_affine_contracts_do_not_depend_on_paper_codes():
    from cxai import Decomposition, Realization
    from cxai.components import AffineDecoder, AffineScore
    from cxai.evaluation.guarantees import is_affine_decoder, is_affine_head

    class NewDecoder(AffineDecoder):
        offset = torch.tensor([1.0])

        def decode(self, w):
            return 2 * w + self.offset

    class NewScore(AffineScore):
        weight = torch.tensor([2.0])
        bias = 0.0

        def __call__(self, z):
            return z @ self.weight

    base = Realization(
        model=Decomposition(lambda x: x, NewScore()),
        k=1,
        E=lambda z: z,
        D=NewDecoder().decode,
    )
    extended = base.extend(AffineAttribution())
    x = torch.tensor([3.0])
    assert extended.induced_predict(x) == extended.recover_from_attributions(x) == 14
    assert guarantees(extended)["exact_induced_recovery"] == "guaranteed"
    assert guarantees(extended)["exact_original_recovery"] == "unknown"
    assert is_affine_decoder(NewDecoder)
    assert is_affine_head(NewScore)
    assert not is_affine_decoder(type("NMF", (), {}))
    assert not is_affine_head(type("AffineHead", (), {}))


def test_catalogue_distinguishes_rational_and_exponential_readouts():
    from cxai.components.rules import rational_presence, saturate
    from cxai.components.spatial import magnitude, rational_magnitude

    signed = torch.tensor([0.0, -1.0, 3.0])
    positive = signed.abs()
    for fn, argument, expected in [
        (rational_presence, positive, positive / (1 + positive)),
        (rational_magnitude, signed, positive / (1 + positive)),
        (saturate, positive, 1 - torch.exp(-positive)),
        (magnitude, signed, 1 - torch.exp(-positive)),
    ]:
        torch.testing.assert_close(fn(argument), expected)
    torch.testing.assert_close(
        rational_presence(positive, scale=2), positive / (2 + positive)
    )


def test_nonlinear_preprocessing_does_not_inherit_the_outer_contract():
    from cxai import Decomposition, Realization
    from cxai.components.channels import AffineHead, identity, sigmoid
    from cxai.components.definitions import Compose, OnInputs

    head = AffineHead(torch.ones(1), 0.0)
    model = Decomposition(identity, head)
    folded = Realization(
        model=model,
        k=1,
        E=identity,
        D=identity,
        sigma=OnInputs(sigmoid, lambda v, i: (v.abs(), i)),
    )
    x = torch.ones(1)
    assert folded.predict(x) != folded.predict(-x)
    torch.testing.assert_close(folded.presences(x), folded.presences(-x))
    assert assess(folded).presence == "y"

    nonlinear = Realization(
        model=Decomposition(identity, Compose(head, torch.square)),
        k=1,
        E=identity,
        D=identity,
    )
    assert not assess(nonlinear).affine_head
    wrapped = Realization(
        model=model, k=1, E=identity, D=Compose(identity, torch.square)
    )
    assert not assess(wrapped).affine_decoder
    assert not assess(wrapped).exact_state
    for method in (nonlinear, wrapped):
        assert "affine-attribution" not in assess(method).extensions
        with pytest.raises(ValueError, match="affine"):
            method.extend(AffineAttribution())


def test_arbitrary_factorization_requires_both_shared_operations():
    from cxai import Decomposition, Realization
    from cxai.components.channels import identity
    from cxai.components.definitions import Compose

    def terms(w):
        return w.sin()

    def recover(v):
        return v.prod()

    model = Decomposition(identity, Compose(recover, terms))
    base = Realization(model=model, k=2, E=identity, D=identity)
    assert assess(base.extend(phi=terms, rho=recover)).induced
    assert not assess(base.extend(phi=torch.cos, rho=recover)).induced
    assert not assess(base.extend(phi=terms, rho=torch.sum)).induced


def test_a_condition_label_cannot_supply_a_missing_proof():
    result = assess("craft")
    assert result.conditional_rule is not None
    without_proof = replace(result, conditional_rule=None)
    claim = without_proof.guarantees(assuming=result.condition)
    assert claim["exact_induced_recovery"] != "guaranteed"


def test_map_readout_uses_the_same_sequence_and_reduction():
    from cxai.components.positions import CoordinateHistory

    spec = specification("cbllm-gen")
    assert assess(spec).score_from_map == "direct"
    other = CoordinateHistory(lambda x: x.square())
    altered = replace(
        spec,
        components=tuple(
            (slot, replace(op, binding=other) if slot == "ell" else op)
            for slot, op in spec.components
        ),
    )
    assert assess(altered).score_from_map == "unknown"


@torch.inference_mode()
def test_affine_terms_work_with_frozen_inference_tensors():
    from cxai.components import GAP, NMF, Layer, Subspaces
    from cxai.components.channels import identity
    from cxai.methods import MCD

    x = torch.tensor([[[1.0, 2.0], [3.0, 1.0]]])
    head = GAP(torch.tensor([2.0, -1.0]), 0.5)
    for method in (
        ICE(Layer(identity), head, NMF(torch.eye(2))),
        MCD(Layer(identity), head, Subspaces([torch.eye(2)[:, :1]])),
    ):
        terms = method.attributions(x)
        torch.testing.assert_close(terms, torch.tensor([4.0, -1.5]))
        torch.testing.assert_close(method.rho(terms), method.induced_predict(x))
        torch.testing.assert_close(
            method.phi.per_cell(method.representations(x)).sum((0, 1)), terms
        )
