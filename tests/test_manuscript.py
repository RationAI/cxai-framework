"""Cross-check executable components against a frozen, adjudicated literature coding.

These tests check what each method supplies. Sample-based numerical checks live
in test_all_variants and do not establish the method-level theorems.
"""

import csv
import re
from pathlib import Path

import pytest
from cxai_demos.index import VARIANTS

from cxai import evaluate, guarantees, specification
from cxai.review import Component
from paper.notation import KEY, LABELS, family, symbol, title

with Path(__file__).with_name("data").joinpath("coding.csv").open(newline="") as file:
    RECORDS = {row["method"]: row for row in csv.DictReader(file)}


def test_coding_is_exhaustive():
    assert len(VARIANTS) == len(RECORDS) == 39
    assert {title(specification(case.id)) for case in VARIANTS} == RECORDS.keys()


@pytest.mark.parametrize("case", VARIANTS, ids=lambda case: case.id)
def test_coded_components(case):
    row = RECORDS[title(specification(case.id))]
    spec = specification(case.id)
    assert row["family"] == family(spec)
    method = case.make()
    spec.check_inventory(method)
    inv = method.inventory()
    for slot, column in (
        ("h", "h"),
        ("g", "g"),
        ("pi", "pi"),
        ("sigma", "sigma"),
        ("D", "A"),
        ("r", "r"),
        ("phi", "Phi"),
        ("rho", "rho"),
        ("tau", "tau"),
        ("ell", "ell"),
        ("alpha", "alpha"),
        ("ell_attr", "ellAttr"),
        ("alpha_attr", "alphaAttr"),
    ):
        expected = row[column].replace("+", "")
        entries = [inv[key] for key in (slot + "_native", slot) if inv.get(key)]
        codes = [
            symbol(Component(e.operation, e.native_scale), spec, slot) for e in entries
        ]
        if slot == "r" and any(c.absolute for c in codes):
            assert (method.native_relevance(case.sample()) >= 0).all()
        actual = "/".join(c.code() for c in codes) or "-"
        assert actual == expected, (case.id, column)
    assert (inv["D"] is None) == (inv["E"] is None)
    assert inv["ell_rel"] is inv["alpha_rel"] is None


def test_recovery_scope():
    supplied = {r["method"] for r in RECORDS.values() if r["rho"] != "-"}
    exact = {r["method"] for r in RECORDS.values() if r["exactScore"] == "y"}
    transferred = {r["method"] for r in RECORDS.values() if r["exactScore"] == "T"}
    reconstructed = {r["method"] for r in RECORDS.values() if r["exactState"] == "y"}
    assert supplied - exact == {"CRP"}
    assert len(supplied) == 14 and len(exact) == 13
    assert transferred == {
        "CBM joint",
        "CBM independent",
        "Graph CBM",
        "LaBo",
        "PCBM",
        "ProtGNN",
    }
    assert (exact | transferred) - reconstructed == {"ICE NMF"}
    assert len((exact | transferred) & reconstructed) == 18


@pytest.fixture(scope="module")
def tables():
    """Inspect the exported table bodies without a manuscript checkout."""
    path = Path(__file__).parents[1] / "paper/generated/results.tex"
    return dict(
        re.findall(r"cxai@([\w-]+)\\endcsname\{%\n(.*?)%\n\}", path.read_text(), re.S)
    )


def test_exported_methods(tables):
    for group in ("components", "checks"):
        ids = [
            key
            for name, body in tables.items()
            if name.startswith(group + "-")
            for key in re.findall(r"^\\instantiationref\{([^}]+)\}", body, re.M)
        ]
        assert sorted(ids) == sorted(case.id for case in VARIANTS)


@pytest.mark.parametrize("case", VARIANTS, ids=lambda case: case.id)
def test_exported_components(tables, case):
    record = RECORDS[title(specification(case.id))]
    body = tables["components-" + record["family"]]
    row = next(
        line
        for line in body.splitlines()
        if line.startswith(r"\instantiationref{" + case.id + "}")
    )
    cells = row.removesuffix(r"\\").split(" & ")
    slots = [
        ("h",),
        ("g",),
        ("pi", "sigma"),
        ("D",),
        ("r_native", "r"),
        ("phi", "rho", "tau"),
        ("ell", "alpha"),
    ]
    if record["family"].startswith("P"):
        slots.append(("ell_attr", "alpha_attr"))
    inv = case.make().inventory()
    for cell, group in zip([*cells[4:6], *cells[7:]], slots, strict=True):
        entries = [inv[k] for k in group if inv.get(k)]
        assert cell.count(r"\ddagger") == sum(e.native_scale for e in entries)
        if not entries:
            assert cell == r"\textemdash"
        else:
            labels = [LABELS[KEY[e.implementation]][0] for e in entries]
            assert (
                re.sub(r"\$\^\{[^}]*\}\$", "", cell)
                .replace("|", "")
                .replace(r"\textemdash", "")
                .replace(",", "")
                .split()
                == labels
            )


@pytest.mark.parametrize("case", VARIANTS, ids=lambda case: case.id)
def test_guarantees_and_transfer(case):
    from cxai.extensions.recipes import AffineAttribution

    method = case.make()
    row = RECORDS[title(specification(case.id))]
    results = guarantees(method)
    assert (results["exact_reconstruction"] == "guaranteed") == (
        row["exactState"] == "y"
    )
    assert (results["exact_induced_recovery"] == "guaranteed") == (
        row["exactScore"] == "y"
    )
    if row["exactScore"] == "T":
        method = method.extend(AffineAttribution())
        assert guarantees(method)["exact_induced_recovery"] == "guaranteed"
    errors = evaluate(method, [case.sample()])
    if row["exactScore"] in {"y", "T"}:
        assert errors["ARE_f_A"] < 1e-7
        assert errors["ARE_f"] == pytest.approx(errors["FE"], abs=1e-7)
        original = guarantees(method)["exact_original_recovery"]
        assert (original == "guaranteed") == (row["exactState"] == "y")
