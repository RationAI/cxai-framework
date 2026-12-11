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
        variants.append((f"{link} · published", method.inventory()))
        if case.extend:
            case.extend(method)
            variants.append((f"{link} · extended", method.inventory()))
    provenance = {
        "published": "",
        "principled": "ᴾ",
        "architecture": "ᴬ",
        "choice": "ᶜ",
        "adapter": "ᴿ",
        "derived": "†",
    }

    def cell(inventory, slot):
        entry = inventory[slot]
        if entry is None:
            return "—"
        label = entry.construction.abbreviation
        index = f"[{entry.output_index}]" if entry.output_index is not None else ""
        target = f" ({entry.target}{index})" if entry.target else ""
        return (
            f"[{label}](catalogue.md#{entry.key}){provenance[entry.provenance]}"
            + ("‡" if entry.native_scale else "")
            + target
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
            ("r", "r_dec"),
            ("phi", "tau"),
            ("rho",),
            ("ell", "alpha"),
            ("ell_attr", "alpha_attr"),
            ("ell_rel", "alpha_rel"),
        ],
        [
            "Relevance r",
            "Attribution Φ, τ",
            "Recovery ρ",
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
        "A dash in a published row means that the method leaves the component unspecified. "
        "Each extended row uses the same fitted parameters. The paper links use the manuscript identifiers.",
        "Run any row in the [variant explorer](../examples/review.ipynb) or with `uv run cxai-run METHOD --extended`. Read the published and extended rows together for alternative displays. FACE explains the full distribution at its pooled decomposition. Its extension moves the dictionary before pooling and attributes one selected decoded class probability (class 0 in the example).",
        "Targets in parentheses identify the original prediction (f), the decoded prediction (f_A), "
        "or the decoded prediction with auxiliary features fixed to a reference (f_ref).",
        "Unmarked entries are published. † marks a derived component and ‡ a native-scale response. "
        "Extension marks indicate a principled construction (ᴾ), architecture (ᴬ), adapter (ᴿ) or choice (ᶜ).",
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
