"""Cross-check executable components against a frozen, adjudicated literature coding.

These tests check what each method supplies. Sample-based numerical checks live
in test_all_variants and do not establish the method-level theorems.
"""

import csv
import os
import re
from pathlib import Path

import pytest
from cxai_demos.index import VARIANTS

from cxai import evaluate, guarantees

ALIASES = {
    "cbm-logits": "CBM joint",
    "cbm-prob": "CBM independent",
    "ice": "ICE NMF",
    "cbllm-gen": "CB-LLM generation",
    "cbllm-cls": "CB-LLM classification",
    "network-dissection": "Network Dissection",
}

with Path(__file__).with_name("data").joinpath("coding.csv").open(newline="") as file:
    RECORDS = {row["method"]: row for row in csv.DictReader(file)}


def test_coding_is_exhaustive():
    assert len(VARIANTS) == len(RECORDS) == 39
    assert {ALIASES.get(case.id, case.name) for case in VARIANTS} == RECORDS.keys()


def code(entry):
    if entry is None:
        return "-"
    return entry.construction.abbreviation + ("~" if entry.native_scale else "")


@pytest.mark.parametrize("case", VARIANTS, ids=lambda case: case.id)
def test_coded_components(case):
    row = RECORDS[ALIASES.get(case.id, case.name)]
    assert (
        row["family"]
        == {
            "supervised-ante": "AS",
            "unsupervised-ante": "AU",
            "supervised-post": "PS",
            "unsupervised-post": "PU",
        }[case.family]
    )
    inv = case.make().inventory()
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
        # The literature coding records derivations separately from the executable rule.
        expected = row[column].replace("+", "")
        actual = code(inv[slot])
        if slot == "r" and "r_native" in inv:
            actual = code(inv["r_native"]) + "/" + actual
        if slot == "r" and case.id in {"lf-cbm", "selective-cbm"}:
            actual = actual.replace("TERM", "|TERM|")
            assert (case.make().native_relevance(case.sample()) >= 0).all()
        # G is a grid qualifier on a construction, not a second operation.
        if column in {"pi", "A"} and expected.rstrip("+~") in {
            "AFFG",
            "CPG",
            "NMFG",
            "SUBG",
            "COMPG",
            "SAEG",
            "GROUPG",
        }:
            actual = actual.rstrip("+~") + "G" + actual[len(actual.rstrip("+~")) :]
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


# When a manuscript checkout is available, also check the source construction
# identifiers, including distinctions hidden by identical abbreviations.
@pytest.fixture
def tex():
    sibling = Path(__file__).resolve().parents[2] / "overleaf/thesis/thesis.tex"
    configured = os.environ.get("CXAI_MANUSCRIPT")
    if configured is None and not sibling.exists():
        pytest.skip("set CXAI_MANUSCRIPT to check the LaTeX source")
    path = Path(configured or sibling)
    source = path.read_text()
    if r"\cxaiData{" in source:
        results = path.with_name("results.tex").read_text()
        bodies = dict(
            re.findall(r"cxai@([\w-]+)\\endcsname\{%\n(.*?)%\n\}", results, re.S)
        )
        source = re.sub(r"\\cxaiData\{([\w-]+)\}", lambda m: bodies[m[1]], source)
    return source


def cells(tex, label, method="ice"):
    end = tex.index(r"\label{" + label + "}")
    figure = tex[tex.rindex(r"\begin{figure}", 0, end) : end]
    row = next(
        line
        for line in figure.splitlines()
        if line.startswith(r"\instantiationref{" + method + "}{")
    )
    return row.removesuffix(r"\\").split(" & ")[1:]


def keys(cell):
    return re.findall(r"\\constructionref\{([^}]+)\}", cell)


FAMILY_FIGURES = {
    "supervised-ante": "instantiations",
    "unsupervised-ante": "learned",
    "supervised-post": "detection",
    "unsupervised-post": "discovery",
}


def test_reviewed_ids_match_the_manuscript(tex):
    ids = []
    for figure in FAMILY_FIGURES.values():
        end = tex.index(r"\label{fig:literature-" + figure + "}")
        body = tex[tex.rindex(r"\begin{figure}", 0, end) : end]
        ids.extend(re.findall(r"^\\instantiationref\{([^}]+)\}", body, re.M))
    assert sorted(ids) == sorted([case.id for case in VARIANTS])


@pytest.mark.parametrize("case", VARIANTS, ids=lambda case: case.id)
def test_registered_rows(tex, case):
    method = case.make()
    row = cells(tex, "fig:literature-" + FAMILY_FIGURES[case.family], case.id)
    inv = method.inventory()
    slots = [
        ("pi", "sigma"),
        ("D",),
        ("r_native", "r"),
        ("phi", "rho", "tau"),
        ("ell", "alpha"),
        ("ell_attr", "alpha_attr"),
    ]
    if len(row) == 11:
        # Some family tables have no separate attribution localization columns.
        row.append(r"\textemdash")
    for cell, group in zip(
        [*row[3:5], *row[6:]], [("h",), ("g",), *slots], strict=True
    ):
        entries = [inv[k] for k in group if inv.get(k)]
        assert keys(cell) == [e.key for e in entries]
        record = RECORDS[ALIASES.get(case.id, case.name)]
        columns = {
            "D": "A",
            "phi": "Phi",
            "ell_attr": "ellAttr",
            "alpha_attr": "alphaAttr",
        }
        derived = sum(
            record[columns.get(k, k)].count("+") for k in group if k != "r_native"
        )
        assert cell.count(r"\dagger") == derived
        assert cell.count(r"\ddagger") == sum(e.native_scale for e in entries)
        if not entries:
            assert cell == r"\textemdash"


def test_full_catalogue(tex):
    from cxai.catalogue import all_constructions
    from cxai.catalogue.spaces import SPACES

    defined = set(re.findall(r"\\constructiondef\{([\w-]+)\}", tex))
    defined.update(re.findall(r"\\hypertarget\{catalogue-([\w-]+)\}", tex))
    assert defined <= all_constructions().keys() | SPACES.keys()
    from cxai.review import specifications

    used = {op.key for s in specifications() for _, op in s.components}
    assert used <= defined


@pytest.mark.parametrize("case", VARIANTS, ids=lambda case: case.id)
def test_guarantees_and_transfer(case):
    from cxai.constructions import AffineAttribution

    method = case.make()
    row = RECORDS[ALIASES.get(case.id, case.name)]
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
