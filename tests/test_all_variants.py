"""One executable contract for every registered method, with and without its extension."""

from importlib import import_module
from inspect import getmembers, getmodule, isclass
from pkgutil import iter_modules
from typing import get_args

import pytest
import torch
from cxai_demos.index import VARIANTS

from cxai import attribution_recovery_error, evaluate, explain, methods
from cxai.catalogue import all_constructions
from cxai.framework import Realization


def test_index_covers_all_implemented_methods():
    discovered = set()
    for module in iter_modules(methods.__path__, methods.__name__ + "."):
        for _, cls in getmembers(import_module(module.name), isclass):
            if cls.__module__ == module.name and issubclass(cls, Realization):
                discovered.add(cls)
    ids = [case.id for case in VARIANTS]
    assert len(set(ids)) == len(ids)
    assert {type(case.make()) for case in VARIANTS} == discovered


CASES = [
    pytest.param(
        case, extended, id=case.id + ("-extended" if extended else "-published")
    )
    for case in VARIANTS
    for extended in ((False, True) if case.extend else (False,))
]


@pytest.mark.parametrize("case,extended", CASES)
def test_run_variant(case, extended):
    method, x = case.make(), case.sample()
    # Tensor layout annotations live on the published method's module.
    module = getmodule(type(method))
    if extended:
        method = case.extend(method)
    assert method.extended == extended
    catalogue = all_constructions()
    inventory = method.inventory()
    for name in ("X", "Z", "Y", "V", "W"):
        assert isinstance(get_args(getattr(module, name))[-1], str)
    for entry in inventory.values():
        if entry:
            assert entry.construction == catalogue[entry.key]

    row = explain(method, x)
    torch.testing.assert_close(row["f"], method.model(x))
    if method.D is not None:
        torch.testing.assert_close(row["f_A"], method.g(method.D(row["C"])))
    for readout, field, target in (
        (method.alpha, "concept_maps", "c"),
        (method.alpha_native, "native_maps", "native_scores"),
    ):
        if readout is None:
            continue
        for i in range(method.k):
            actual = readout(row[field][..., i])
            torch.testing.assert_close(
                torch.as_tensor(actual).to(row[target]), row[target][i]
            )
    if method.alpha_attr:
        torch.testing.assert_close(
            method.alpha_attr(row["attribution_maps"]), row["phi"]
        )
    if method.alpha_rel:
        # The hybrid models localize direct relevance with the auxiliary branch intact.
        direct = case.id in {"pcbm-h", "cbllm-gen"}
        expected = row["r"] if direct else method.tau(row["phi"])
        torch.testing.assert_close(method.alpha_rel(row["relevance_maps"]), expected)
        if "r_dec" in row:
            torch.testing.assert_close(row["r_dec"], method.tau(row["phi"]))
    if method.rho:
        target = row.get("f_A", row["f"])
        if case.id == "face":
            target = target[0]
        torch.testing.assert_close(row["recovered"], method.rho(row["phi"]))
        if inventory["phi"].construction.abbreviation == "IG":
            # Numerical quadrature is an approximation to the exact path integral.
            torch.testing.assert_close(row["recovered"], target, atol=1e-5, rtol=1e-5)
        elif case.id in {"face", "ibd"}:
            # At the worked input GI leaves a nonlinear residual for FACE,
            # and IBD retains only the named terms of its original logit.
            expected = row["f"] if case.id == "ibd" else target
            assert abs(float(row["recovered"] - expected)) > 1e-5
        else:
            torch.testing.assert_close(row["recovered"], target)
    if extended:
        assert has_triplet(method)
        torch.testing.assert_close(method.rho(method.phi(row["C"])), row["recovered"])
    for key in ("z", "f", "C", "phi", "c", "r", "f_A"):
        if isinstance(row.get(key), torch.Tensor):
            assert torch.isfinite(row[key]).all()


@pytest.mark.parametrize("method_id", ["tcav", "cbllm-gen"])
def test_attribution_readout_is_separate_from_direct_relevance(method_id):
    case = next(c for c in VARIANTS if c.id == method_id)
    method = case.extend(case.make())
    row = explain(method, case.sample())
    torch.testing.assert_close(row["r_dec"], method.tau(row["phi"]))
    torch.testing.assert_close(row["r"], method.r(case.sample()))


def test_catalogue_loads_without_importing_variants_agents_or_demos():
    import os
    import subprocess
    import sys
    from pathlib import Path

    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from cxai.catalogue import all_constructions
assert {'nmf', 'nearest', 'activation-from-localization', 'recovery-sum'} <= all_constructions().keys()
assert not any(name.startswith(('cxai_demos', 'cxai.methods', 'cxai.agents')) for name in sys.modules)
""",
        ],
        check=True,
        env=env,
    )


def test_scalar_recovery_requires_an_explicit_output_index_for_vector_predictions():
    case = next(c for c in VARIANTS if c.id == "face")
    method = case.extend(case.make())
    with pytest.raises(ValueError, match="output_index"):
        evaluate(method, [case.sample()])


@pytest.mark.parametrize(
    "case", [c for c in VARIANTS if c.domain == "vehicles"], ids=lambda c: c.id
)
def test_image_target_switch(case):
    x = case.sample()
    bicycle = explain(case.for_image_class("Bicycle").make(), x)
    motorcycle = case.for_image_class("Motorcycle")
    method = motorcycle.make()
    original = explain(method, x)
    method = motorcycle.extend(method)
    extended = explain(method, x)
    torch.testing.assert_close(original["f"], extended["f"])
    if case.id == "face":
        torch.testing.assert_close(original["f"], bicycle["f"])
        first = case.for_image_class("Bicycle")
        other = first.make()
        other = first.extend(other)
        # Complementary binary probabilities have opposite gradients.
        torch.testing.assert_close(extended["phi"], -explain(other, x)["phi"])
    else:
        assert not torch.isclose(bicycle["f"], original["f"])
    if case.id == "tcav":
        assert bicycle["c"].tolist() == original["c"].tolist() == [1, 1, 1]
        assert bicycle["r"].tolist() == [1, 0, 0]
        assert original["r"].tolist() == [1, 0, 1]


def has_triplet(method):
    return all(op is not None for op in (method.phi, method.rho, method.tau))


def test_triplet_coverage():
    published = {"phi": 0, "rho": 0, "triplet": 0}
    for case in VARIANTS:
        method = case.make()
        published["phi"] += method.phi is not None
        published["rho"] += method.rho is not None
        published["triplet"] += has_triplet(method)
        extended = case.extend(method)
        assert has_triplet(extended)
        assert not has_triplet(method)
    assert published == {"phi": 15, "rho": 14, "triplet": 0}


def test_recovery_error_uses_fixed_readout_and_selected_coordinate():
    case = next(c for c in VARIANTS if c.id == "face").for_image_class("Motorcycle")
    method = case.make()
    method = case.extend(method)
    x = case.sample()

    def distance(f, recovered):
        return (f(x) - recovered(x)).abs()

    error = attribution_recovery_error(method, distance, induced=True, output_index=1)
    expected = (
        method.induced_predict(x)[1] - method.recover_from_attributions(x)
    ).abs()
    torch.testing.assert_close(error, expected)
    assert error > 0
    errors = evaluate(method, [x], output_index=1)
    assert errors["ARE_f_A"] == pytest.approx(float(expected))
    assert errors["ARE_f"] == pytest.approx(
        float(
            distance(lambda x: method.predict(x)[1], method.recover_from_attributions)
        )
    )
    assert errors["FE"] == pytest.approx(
        float(torch.linalg.vector_norm(method.predict(x) - method.induced_predict(x)))
    )
    assert errors["FE_target"] == pytest.approx(
        float((method.predict(x)[1] - method.induced_predict(x)[1]).abs())
    )
