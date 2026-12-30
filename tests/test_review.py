"""Cross-check the derived claims against independent, frozen review results."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from cxai_demos.index import VARIANTS

from cxai import compare, evaluate, guarantees, specification
from cxai.catalogue import all_constructions
from cxai.catalogue.rules import minimum_indicator
from cxai.constructions import (
    AffineAttribution,
    RelevanceFromAttribution,
    RescaleNativeActivation,
)
from cxai.methods import ICE
from cxai.review import assess, specifications


def test_reproduce_both_experiments():
    with Path(__file__).with_name("data").joinpath("coding.csv").open() as stream:
        expected = list(csv.DictReader(stream))
    actual = []
    for spec in specifications():
        record = spec.coding(all_constructions()) | assess(spec).coding()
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
        assert extension.inventory()["sigma"].key == "rescale-native"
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
    assert not assess(replace(ice, coupling="")).induced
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


def test_catalogue_definitions_have_named_mathematical_fields():
    from cxai.catalogue.spaces import SPACES

    operations = all_constructions()
    assert operations.keys().isdisjoint(SPACES)
    for key, entry in (operations | SPACES).items():
        assert entry.math and len(dict(entry.math)) == len(entry.math), key
        assert all(name and value.strip() for name, value in entry.math), key


def test_catalogue_distinguishes_rational_and_exponential_readouts():
    from cxai.catalogue.rules import rational_presence, saturate
    from cxai.catalogue.spatial import magnitude, rational_magnitude

    operations = all_constructions()
    signed = torch.tensor([0.0, -1.0, 3.0])
    positive = signed.abs()
    for key, fn, argument, expected in [
        ("saturating-presence", rational_presence, positive, positive / (1 + positive)),
        ("magnitude", rational_magnitude, signed, positive / (1 + positive)),
        ("exponential-presence", saturate, positive, 1 - torch.exp(-positive)),
        ("exponential-magnitude", magnitude, signed, 1 - torch.exp(-positive)),
    ]:
        assert operations[key].implementation is fn
        torch.testing.assert_close(fn(argument), expected)
    torch.testing.assert_close(
        rational_presence(positive, scale=2), positive / (2 + positive)
    )
