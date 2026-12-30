"""Export notebook configurations and generate the method tables and catalogue."""

import argparse
import inspect
import json
from pathlib import Path
from typing import get_args

from cxai.catalogue import all_constructions
from cxai.catalogue.spaces import SPACES

ROOT = Path(__file__).resolve().parents[1]


def source_link(operation, label="Python"):
    source = Path(inspect.getfile(operation)).resolve().relative_to(ROOT)
    line = inspect.getsourcelines(operation)[1]
    return f"[{label}](../{source.as_posix()}#L{line})"


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in [headers, ["---"] * len(headers), *rows]
    )


def results(domain, cases):
    variants = []
    spaces = []
    for case in cases:
        if case.domain != domain:
            continue
        method = case.make()
        link = f"[{case.name}]({case.reference_link})"
        module = inspect.getmodule(type(method))
        spaces.append(
            [
                f"{link} · [{case.id}]({case.paper})",
                case.family,
                *[
                    get_args(getattr(module, symbol))[-1]
                    for symbol in ("X", "Z", "Y", "V", "W")
                ],
            ]
        )
        variants.append((f"{link} · original", method.inventory()))
        if case.extend:
            method = case.extend(method)
            variants.append((f"{link} · extended", method.inventory()))

    def cell(inventory, slot):
        entry = inventory[slot]
        if entry is None:
            return "—"
        label = entry.construction.abbreviation
        return f"[{label}](catalogue.md#{entry.key})" + (
            "‡" if entry.native_scale else ""
        )

    def render(slots, headers):
        return table(
            ["Method", *headers],
            [
                [
                    label,
                    *[
                        ", ".join(
                            dict.fromkeys(cell(inv, k) for k in group if k in inv)
                        )
                        for group in slots
                    ],
                ]
                for label, inv in variants
            ],
        )

    model = render(
        [("h",), ("g",), ("pi", "sigma_native", "sigma"), ("E", "D")],
        ["Extractor h", "Head g", "Probe πᵢ, activation σᵢ", "Autoencoder (E, D)"],
    )
    explanation = render(
        [
            ("r_native", "r", "r_dec"),
            ("phi",),
            ("rho",),
            ("tau",),
            ("ell_native", "alpha_native", "ell", "alpha"),
            ("ell_attr", "alpha_attr"),
            ("ell_rel", "alpha_rel"),
        ],
        [
            "Relevance r",
            "Contributions Φ",
            "Recovery ρ",
            "Relevance readout τ",
            "Concept ℓᵢ, αᵢ",
            "Attribution ℓ, α",
            "Relevance ℓ, α",
        ],
    )
    space_table = table(["Variant · paper", "Family", "X", "Z", "Y", "Vᵢ", "W"], spaces)
    return "\n\n".join(["## " + domain.capitalize(), space_table, model, explanation])


def derived_methods():
    """Show the executable definitions without maintaining parallel snippets."""
    from cxai_demos.variants import VARIANTS

    from cxai.review import assess
    from cxai.review.specifications import SLOTS

    rows = []
    code = []
    for cls in VARIANTS:
        parent = cls.__base__
        change = []
        changed = []
        for field, slot in SLOTS.items():
            if slot not in vars(cls):
                continue
            verb = (
                "Restrict"
                if slot == "g"
                else ("Replace" if getattr(parent, slot) is not None else "Add")
            )
            change.append(f"{verb} `{slot}`")
            item = all_constructions()[cls.specification.operation(field)]
            changed.append(source_link(item.implementation, item.title))
        claims = assess(cls).guarantees()
        rows.append(
            [
                source_link(cls, cls.__name__),
                parent.__name__,
                ", ".join(change),
                ", ".join(changed),
                claims["exact_induced_recovery"],
                claims["exact_original_recovery"],
            ]
        )
        code.append(inspect.getsource(cls).rstrip())

    return [
        "## Derived methods",
        "These examples reuse a fitted parent via `Child.from_realization(parent)` or "
        "inherit its fitting procedure. They do not add publications to the evaluation. "
        "The last two columns concern attribution recovery.",
        table(
            [
                "Class",
                "Parent",
                "Change",
                "Constructions",
                "Induced score",
                "Original score",
            ],
            rows,
        ),
        "The [executable examples](../examples/cxai_demos/variants.py) use the vehicle image grid for spatial readouts. "
        "Follow a class link to see its declaration or a construction link to inspect its requirements and implementation.",
        "ICECoverage measures mask area as a fraction of the image. ICEOccurrence tests whether any pixel is selected. "
        "ICE retains its native mean. MCD keeps its original display as `native_maps` and "
        "adds a blockwise map with value $t/(0.5+t)$ at cell norm $t$. "
        "SoftTCAV changes the reported presence while retaining the sensitivity test. "
        "LimitingDCR changes the reported relevance while retaining the prediction gate.",
        "```python\n" + "\n\n\n".join(code) + "\n```",
        "### Applying a construction directly",
        "```python\n"
        "from cxai.constructions import FitProbeDecoder, RelevanceFromAttribution\n"
        "from cxai.catalogue.rules import minimum_indicator\n\n"
        "decoded = tcav.extend(FitProbeDecoder(calibration_states))\n"
        "limiting = dcr.modify(RelevanceFromAttribution(minimum_indicator))\n"
        "```",
        "Each row of `calibration_states` is a latent vector from the fitted probe layer. "
        "Least squares adds a decoder without guaranteeing exact reconstruction. "
        "DCR marks every tied minimum. Its original gates remain available in `explain`.",
    ]


def method_contracts():
    """Render the same class declarations and deductions used by paper/build.py."""
    from cxai.review import assess
    from cxai.review.specifications import declared_methods, publication, reviewed

    catalogue = all_constructions()
    methods = sorted(
        declared_methods(), key=lambda cls: (reviewed(cls).family, cls.__name__.lower())
    )
    columns = (
        "exact_reconstruction",
        "exact_induced_recovery",
        "exact_original_recovery",
    )
    rows, sections = [], []
    labels = dict(
        h="Extractor h",
        g="Head g",
        Ei="Probe Eᵢ",
        A="Decoder D",
        sigma="Activation σᵢ",
        r="Relevance r",
        Phi="Attributions Φ",
        rho="Recovery ρ",
        tau="Relevance readout τ",
        ell="Concept map ℓᵢ",
        alpha="Concept aggregation αᵢ",
        ellAttr="Attribution map",
        alphaAttr="Attribution aggregation",
        ellRel="Relevance map",
        alphaRel="Relevance aggregation",
    )

    for cls in methods:
        spec = reviewed(cls)
        _, family, description = publication(cls)
        result = assess(cls)
        claims = result.guarantees()
        rows.append(
            [
                family,
                f"[{spec.method}](#{cls.__name__.lower()})",
                *(claims[c] for c in columns),
            ]
        )
        parts = []
        for field, op in spec.components:
            item = catalogue[op.key]
            qualifiers = [
                name
                for flag, name in (
                    (op.grid, "cellwise"),
                    (op.native, "native scale"),
                    (op.inferred, "inferred"),
                    (op.absolute, "absolute value"),
                )
                if flag
            ]
            parts.append(
                [
                    labels[field],
                    f"[{item.title}](catalogue.md#{op.key})",
                    ", ".join(qualifiers) or "—",
                ]
            )
        fit = getattr(cls, "fit", None)
        signature = inspect.signature(cls)
        call = str(signature)
        for param in signature.parameters.values():
            call = call.replace(
                inspect.formatannotation(param.annotation), param.annotation.__name__
            )
        constructor = f"`{cls.__name__}{call}`"
        if fit:
            constructor += f"\n\n`{cls.__name__}.fit{inspect.signature(fit)}`\n\n{inspect.getdoc(fit)}"
        code = inspect.getsource(cls).rstrip()
        lines = [
            f"## {cls.__name__}",
            f"[Publication]({spec.source}) · {source_link(cls)} · {family} · Review row {spec.id}",
            " ".join(description.split()),
            constructor,
            "<details>\n<summary>Executable declaration</summary>\n\n"
            "```python\n" + code + "\n```\n\n</details>",
            table(["Component", "Construction", "Qualification"], parts),
            ("**Conditional recovery.** " if result.condition else "**Recovery.** ")
            + result.reason,
        ]
        if result.condition:
            conditional = result.guarantees(assuming=result.condition)
            lines.append(
                f"With `assuming=\"{result.condition}\"` and the stated construction, "
                f"induced recovery is {conditional['exact_induced_recovery']} "
                f"and original recovery is {conditional['exact_original_recovery']}."
            )
        if result.extensions:
            lines.append(
                "**Extensions.** "
                + ", ".join(f"`{op}`" for op in result.extensions)
                + "."
            )
        if result.modifications:
            lines.append(
                "**Modifications.** "
                + ", ".join(f"`{op}`" for op in result.modifications)
                + "."
            )
        sections.append("\n\n".join(lines))
    return (
        "\n\n".join(
            [
                "# Methods and their guarantees",
                "Generated by `scripts/build_docs.py` from the Python classes and "
                "[theorem checks](../src/cxai/review/theory.py). These are the base methods. "
                "Only specified components appear below. Inferred components follow from the "
                "method's equations. A native score need not lie in [0, 1].",
                "Reconstruction asks whether $D(E(z))=z$. Induced recovery asks whether "
                r"$\rho(\Phi(C(x)))=g(D(C(x)))$. Original recovery compares the same recovered value with $f(x)$.",
                table(
                    [
                        "Family",
                        "Method",
                        "Reconstruction",
                        "Induced recovery",
                        "Original recovery",
                    ],
                    rows,
                ),
                "**Guaranteed** means the component contracts imply equality in exact arithmetic. "
                "**Unknown** means the checks do not establish it. **Unavailable** means a required component is absent.",
                "`guarantees(ICE)` checks sufficient conditions on the class declaration. "
                "`guarantees(ice)` inspects one fitted object, including its shared parameters. "
                "`evaluate(ice, xs)` measures errors on samples. "
                "See the [library guide](library.md) for fitting and [review guide](../paper/README.md) "
                "for extensions, including constructions requiring a choice of display or readout.",
                "The [declaration code](../src/cxai/declarations.py) binds each `Parameter` once. "
                "A dictionary encoder `E` determines its individual probes. TCAV supplies the probes "
                "directly. `OnInputs` supplies arguments that depend on the input. Expand a class below "
                "to trace the same head or dictionary through several components.",
                *derived_methods(),
                *sections,
            ]
        )
        + "\n"
    )


def math_fields(entry):
    """Render the same named fields as the paper, without table line breaks."""
    return "\n\n".join(
        f"**{key.replace('_', ' ').capitalize()}** " + value.replace(r"\newline ", " ")
        for key, value in entry.math
    )


def catalogue():
    lines = [
        "# Catalogue of constructions",
        "",
        "Follow an abbreviation from the [method tables](results.md) to its definition and Python implementation. MEAN and MAG have distinct entries for the different quantities they act on.",
        "",
    ]
    for key, space in sorted(SPACES.items()):
        lines.extend(
            [
                f'<a id="{key}"></a>',
                "",
                f"### {space.abbreviation} · {space.meaning}",
                "",
                math_fields(space),
                "",
                "[Space definitions](../src/cxai/catalogue/spaces.py)",
                "",
            ]
        )
    for block in all_constructions().values():
        meaning = " ".join(inspect.getdoc(block.implementation).split())
        lines.extend(
            [
                f'<a id="{block.key}"></a>',
                "",
                f"### {block.abbreviation} · {block.title}",
                "",
                math_fields(block),
                "",
                f"{meaning} {source_link(block.implementation)}",
                "",
            ]
        )
    return "\n".join(lines)


def sync_instances(check, name, domain):
    """Export the notebook's configuration cells for Python-only callers."""
    notebook = ROOT / f"examples/{domain}/worked_instances.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    recipes = [
        "".join(cell["source"]).rstrip()
        for cell in cells
        if cell["cell_type"] == "code"
        and f"{name}-instance" in cell["metadata"].get("tags", [])
    ]
    header = '"""Generated from worked_instances.ipynb by scripts/build_docs.py."""'
    content = header + "\n# ruff: noqa: E402\n\n" + "\n\n\n".join(recipes) + "\n"
    exported = ROOT / f"examples/cxai_demos/{name}_instances.py"
    if exported.is_file() and exported.read_text() == content:
        return
    if check:
        raise SystemExit(
            f"Regenerate {name}_instances.py from the notebook with scripts/build_docs.py"
        )
    exported.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="report stale documents without writing"
    )
    args = parser.parse_args()
    sync_instances(args.check, "vehicle", "vehicles")
    sync_instances(args.check, "text", "text")
    sync_instances(args.check, "graph", "graphs")
    from cxai_demos.index import VARIANTS

    tables = [
        "# Method tables",
        "These tables describe the worked examples. Each extended row shows one choice "
        "of components for that example. See [Methods and their guarantees](methods.md) "
        "for the class restrictions, other constructions and their recovery guarantees.",
        f"All {len(VARIANTS)} reviewed variants have executable configurations. "
        f"{sum(case.extend is not None for case in VARIANTS)} also have an executable extension.",
        "The three attribution columns record the contribution function Φ, the fixed recovery function ρ, and the bounded relevance readout τ. A specified ρ can have nonzero recovery error. A dash in an original row means that the method leaves the component unspecified. "
        "Each extended row uses the same fitted parameters. The paper links use the manuscript identifiers.",
        "Open the [interactive demo](index.html) for selected examples. Run any row in the [notebook](../examples/review.ipynb) or with `uv run cxai-run METHOD --extended`. Read the original and extended rows together for alternative displays. FACE explains the full distribution at its pooled decomposition. Its extension moves the dictionary before pooling and attributes one selected decoded class probability (class 0 in the example).",
        "A recovery rule gives a value to compare with the original and induced predictions. For PCBM-h, generative CB-LLM, ClassifSAE and MLP SAE, the extension fixes auxiliary information to a reference value.",
        "‡ marks a native-scale response. Compare each pair of rows to see which components change.",
        *[
            results(domain, VARIANTS)
            for domain in dict.fromkeys(case.domain for case in VARIANTS)
        ],
    ]
    files = {
        ROOT / "docs/methods.md": method_contracts(),
        ROOT / "docs/results.md": "\n\n".join(tables) + "\n",
        ROOT / "docs/catalogue.md": catalogue(),
    }
    for path, content in files.items():
        if args.check:
            if not path.is_file() or path.read_text() != content:
                raise SystemExit(
                    f"Regenerate {path.relative_to(ROOT)} with scripts/build_docs.py"
                )
        else:
            path.write_text(content)


if __name__ == "__main__":
    main()
