"""Export notebook configurations and generate the method tables and catalogue."""

import argparse
import inspect
import json
from pathlib import Path
from typing import get_args

from cxai.catalogue import all_constructions
from cxai.catalogue.spaces import SPACES

ROOT = Path(__file__).resolve().parents[1]


def source_link(operation):
    source = Path(inspect.getfile(operation)).resolve().relative_to(ROOT)
    line = inspect.getsourcelines(operation)[1]
    return f"[Python](../{source.as_posix()}#L{line})"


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
        [("h",), ("g",), ("pi", "sigma"), ("E", "D")],
        ["Extractor h", "Head g", "Probe πᵢ, activation σᵢ", "Autoencoder (E, D)"],
    )
    explanation = render(
        [
            ("r_native", "r", "r_dec"),
            ("phi",),
            ("rho",),
            ("tau",),
            ("ell", "alpha"),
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
