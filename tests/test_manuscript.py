"""Integration with the sibling manuscript checkout; standalone numerical tests run everywhere."""

import os
import re
from pathlib import Path

import pytest
from cxai_demos.index import VARIANTS
from cxai_demos.vehicle_figure import figure_errors, figure_explanation
from cxai_demos.vehicle_instances import (
    extend_vehicle_tcav,
    vehicle_ice,
    vehicle_tcav,
)

from cxai.datasets.vehicles import dataset
from cxai.extensions.ice import extend_ice


@pytest.fixture
def tex():
    sibling = Path(__file__).resolve().parents[2] / "overleaf/thesis/thesis.tex"
    configured = os.environ.get("CXAI_MANUSCRIPT")
    if configured is None and not sibling.exists():
        pytest.skip("set CXAI_MANUSCRIPT to check the LaTeX source")
    return Path(configured or sibling).read_text()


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


def test_published_ice_row(tex):
    inv = vehicle_ice(0).inventory()
    model = cells(tex, "fig:literature-discovery")
    assert [keys(c) for c in model[:5]] == [
        [k]
        for k in (
            "image-space",
            "logit-space",
            "nonnegative-space",
            inv["h"].key,
            inv["g"].key,
        )
    ]
    assert model[5] == r"$\mathbb R_+^G$"
    assert inv["E"].key == inv["D"].key
    for cell, slots in zip(
        model[6:],
        (
            ("pi", "sigma"),
            ("E",),
            ("r",),
            ("phi", "tau"),
            ("ell", "alpha"),
            ("ell_attr", "alpha_attr"),
        ),
        strict=True,
    ):
        assert keys(cell) == [inv[k].key for k in slots if inv[k]]
        if all(inv[k] is None for k in slots):
            assert cell == r"\textemdash"
        elif any(inv[k] is None for k in slots):
            assert r"\textemdash" in cell
    assert inv["ell_rel"] is inv["alpha_rel"] is None


def test_extended_ice_row(tex):
    ice = vehicle_ice(0)
    extend_ice(ice, size=(72, 72))
    inv = ice.inventory()
    row = cells(tex, "fig:extensions-unsupervised-post")
    assert r"\alpha_i\circ m_i" in row[0] and r"r_\Phi" in row[2]
    all_slots = (
        ("sigma",),
        ("E",),
        ("r",),
        ("phi", "tau"),
        ("ell", "alpha"),
        ("ell_attr", "alpha_attr"),
        ("ell_rel", "alpha_rel"),
    )
    marks = {"principled": "p", "choice": "c", "architecture": "a"}
    for index, (cell, slots) in enumerate(zip(row, all_slots, strict=True)):
        if index not in (0, 2):
            assert keys(cell) == [inv[k].key for k in slots]
        assert re.findall(r"\\mathsf ([pca])", cell) == [
            marks[inv[k].provenance] for k in slots if inv[k].provenance in marks
        ]


def test_guarantee_row(tex):
    assert cells(tex, "fig:guarantees-unsupervised-post") == [
        r"$\checkmark$",
        r"\textemdash",
        r"$\mathsf R$",
        r"$\checkmark^p$",
        r"$\checkmark$",
        r"$\checkmark^p$",
        r"$\checkmark^p$",
        r"\textemdash",
        r"\textemdash",
    ]


def test_figure_error_rows(tex):
    end = tex.index(r"\label{fig:vehicle-mock-example}")
    figure = tex[tex.rindex(r"\begin{figure}", 0, end) : end]
    errors = figure_errors([figure_explanation(x) for x in dataset().values()])
    score_line = next(
        line for line in figure.splitlines() if line.startswith("$F$ (RMSE)")
    )
    displayed = [float(v) for v in re.findall(r"& \$([.\d]+)\$", score_line)]
    assert displayed == [
        round(errors[k + "_F"], 2) for k in ("FE", "RCE", "PCE", "ACE")
    ]
    decision_line = next(
        line for line in figure.splitlines() if line.startswith("$f$ (disagreement)")
    )
    fractions = re.findall(r"& \$(\d+)/(\d+)\$", decision_line)
    assert [int(n) / int(d) for n, d in fractions] == [
        errors[k + "_f"] for k in ("FE", "RCE", "PCE", "ACE")
    ]
    assert float(re.search(r"\\recerror=([.\d]+)", figure)[1]) == errors["RE"]
    assert (
        float(re.search(r"\\atcomp_\{F_A\}=([.\d]+)", figure)[1]) == errors["ACE_F_A"]
    )


def test_tcav_rows(tex):
    method = vehicle_tcav(0)
    inv = method.inventory()
    row = cells(tex, "fig:literature-detection", "tcav")
    assert [keys(c) for c in row[:5]] == [
        [k]
        for k in (
            "image-space",
            "logit-space",
            "vector-space",
            inv["h"].key,
            inv["g"].key,
        )
    ]
    assert row[5] == r"$\mathbb R$"
    assert keys(row[6]) == [inv["pi"].key, inv["sigma"].key]
    assert r"\dagger" in row[6] and inv["sigma"].provenance == "derived"
    assert keys(row[8]) == [inv["r"].key]
    assert all(row[i] == r"\textemdash" for i in (7, 9, 10, 11))
    extend_vehicle_tcav(method)
    inv = method.inventory()
    row = cells(tex, "fig:extensions-supervised-post", "tcav")
    slots = [
        ("sigma",),
        ("D",),
        ("r", "r_dec"),
        ("phi", "tau"),
        ("ell", "alpha"),
        ("ell_attr", "alpha_attr"),
        ("ell_rel", "alpha_rel"),
    ]
    marks = {"adapter": "r", "principled": "p", "choice": "c"}
    for names, cell in zip(slots, row, strict=True):
        expected = [inv[k].key for k in names if k != "r_dec"]
        assert keys(cell) == expected
        assert re.findall(r"\\mathsf ([prc])", cell) == [
            marks[inv[k].provenance] for k in names if inv[k].provenance in marks
        ]
    assert r"r_\Phi" in row[2] and inv["r_dec"].key == "relevance-from-attribution"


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
        ("r",),
        ("phi", "tau"),
        ("ell", "alpha"),
        ("ell_attr", "alpha_attr"),
    ]
    for cell, group in zip(
        [*row[3:5], *row[6:]], [("h",), ("g",), *slots], strict=True
    ):
        entries = [inv[k] for k in group if inv.get(k)]
        assert keys(cell) == [e.key for e in entries]
        assert cell.count(r"\dagger") == sum(e.provenance == "derived" for e in entries)
        assert cell.count(r"\ddagger") == sum(e.native_scale for e in entries)
        if not entries:
            assert cell == r"\textemdash"
    if not case.extend:
        return
    case.extend(method)
    inv = method.inventory()
    row = cells(tex, "fig:extensions-" + case.family, case.id)
    marks = {"adapter": "r", "architecture": "a", "principled": "p", "choice": "c"}
    for cell, group in zip(
        row,
        [
            ("sigma",),
            ("D",),
            ("r", "r_dec"),
            ("phi", "tau"),
            ("ell", "alpha"),
            ("ell_attr", "alpha_attr"),
            ("ell_rel", "alpha_rel"),
        ],
        strict=True,
    ):
        entries = [inv[k] for k in group if inv.get(k)]
        if r"\shortstack" in cell:
            # One row records both the published structural support and our alternative.
            original = method.published_inventory()[group[0]]
            assert original is not None
            entries.insert(0, original)
        # Two generic compositions are printed as formulas in the manuscript.
        cell = cell.replace(
            r"\alpha_i\circ m_i", r"\constructionref{activation-from-localization}{}"
        )
        cell = cell.replace(
            r"r_\Phi", r"\constructionref{relevance-from-attribution}{}"
        )
        assert keys(cell) == [e.key for e in entries]
        assert re.findall(r"\\mathsf ([prac])", cell) == [
            marks[e.provenance] for e in entries if e.provenance in marks
        ]


def test_full_catalogue(tex):
    from cxai.catalogue import all_constructions
    from cxai.catalogue.spaces import SPACES

    defined = set(re.findall(r"\\constructiondef\{([\w-]+)\}", tex))
    defined.update(re.findall(r"\\hypertarget\{catalogue-([\w-]+)\}", tex))
    assert defined <= all_constructions().keys() | SPACES.keys()
