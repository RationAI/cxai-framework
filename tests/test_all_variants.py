"""One executable contract for every registered method, with and without its extension."""

from importlib import import_module
from inspect import getmembers, getmodule, isclass
from pkgutil import iter_modules
from typing import get_args

import pytest
import torch
from cxai_demos.index import VARIANTS

from cxai import variants
from cxai.assembly import Method
from cxai.catalogue import all_constructions
from cxai.inventory import SCORE_SLOTS


def test_index_covers_all_implemented_methods():
    discovered = set()
    for module in iter_modules(variants.__path__, variants.__name__ + "."):
        for _, cls in getmembers(import_module(module.name), isclass):
            if cls.__module__ == module.name and issubclass(cls, Method):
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
    if extended:
        case.extend(method)
    assert method.extended == extended
    catalogue = all_constructions()
    inventory = method.inventory()
    for name in ("X", "Z", "Y", "V", "W"):
        assert isinstance(get_args(getattr(getmodule(type(method)), name))[-1], str)
    for slot, entry in inventory.items():
        if entry:
            assert entry.construction == catalogue[entry.key]
            if slot in SCORE_SLOTS:
                assert entry.target in ("f", "f_A", "f_ref")

    row = method.explain(x)
    torch.testing.assert_close(row["f"], method.model(x))
    if method.autoencoder:
        torch.testing.assert_close(
            row["f_A"], method.autoencoder.induced(method.model)(x)
        )
    if method.alpha:
        field, target = (
            ("native_maps", "native_scores")
            if inventory["ell"].native_scale
            else ("concept_maps", "c")
        )
        for i in range(method.k):
            actual = method.alpha(row[field][..., i])
            torch.testing.assert_close(
                torch.as_tensor(actual).to(row[target]), row[target][i]
            )
    if method.alpha_attr:
        assert row.targets["attribution_maps"] == row.targets["phi"]
        torch.testing.assert_close(
            method.alpha_attr(row["attribution_maps"]), row["phi"]
        )
    if method.alpha_rel:
        target = row.targets["relevance_maps"]
        matches = [key for key in ("r", "r_dec") if row.targets.get(key) == target]
        assert len(matches) == 1
        torch.testing.assert_close(
            method.alpha_rel(row["relevance_maps"]), row[matches[0]]
        )
    if method.rho:
        assert inventory["rho"].provenance == inventory["phi"].provenance
        assert row.targets["recovered"] == row.targets["phi"]
        score = "f" if row.targets["recovered"] == "f" else "f_A"
        torch.testing.assert_close(row["recovered"], row[score])
    for key in ("z", "f", "C", "phi", "c", "r", "f_A"):
        if isinstance(row.get(key), torch.Tensor):
            assert torch.isfinite(row[key]).all()


def test_explanations_name_different_predictions():
    cases = {case.id: case for case in VARIANTS}
    for key, expected in {
        "tcav": {"r": "f", "phi": "f_A", "r_dec": "f_A", "relevance_maps": "f_A"},
        "cbllm-gen": {
            "r": "f",
            "phi": "f_ref",
            "r_dec": "f_ref",
            "relevance_maps": "f",
        },
    }.items():
        case = cases[key]
        method = case.make()
        case.extend(method)
        report = method.explain(case.sample())
        assert expected.items() <= report.targets.items()


def test_catalogue_loads_without_importing_variants_or_demos():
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
assert {'nmf', 'nearest', 'activation-from-localization', 'reference-sum'} <= all_constructions().keys()
assert not any(name.startswith(('cxai_demos', 'cxai.variants')) for name in sys.modules)
""",
        ],
        check=True,
        env=env,
    )


def test_incompatible_recovery_target_is_rejected():
    from cxai.catalogue.model import reference_sum
    from cxai.inventory import Inventory, Published

    with pytest.raises(ValueError, match="same prediction"):
        Inventory(
            **Published(target="f_A", phi=reference_sum),
            **Published(target="f", rho=reference_sum),
        )


@pytest.mark.parametrize(
    "case", [c for c in VARIANTS if c.domain == "vehicles"], ids=lambda c: c.id
)
def test_image_target_switch(case):
    x = case.sample()
    bicycle = case.for_image_class("Bicycle").make().explain(x)
    motorcycle = case.for_image_class("Motorcycle")
    method = motorcycle.make()
    original = method.explain(x)
    motorcycle.extend(method)
    extended = method.explain(x)
    torch.testing.assert_close(original["f"], extended["f"])
    if case.id == "face":
        torch.testing.assert_close(original["f"], bicycle["f"])
        assert extended.target_label("phi") == "f_A[1]"
        first = case.for_image_class("Bicycle")
        other = first.make()
        first.extend(other)
        # Complementary binary probabilities have opposite gradients.
        torch.testing.assert_close(extended["phi"], -other.explain(x)["phi"])
    else:
        assert not torch.isclose(bicycle["f"], original["f"])
    if case.id == "tcav":
        assert bicycle["c"].tolist() == original["c"].tolist() == [1, 1, 1]
        assert bicycle["r"].tolist() == [1, 0, 0]
        assert original["r"].tolist() == [1, 0, 1]
