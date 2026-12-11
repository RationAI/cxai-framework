"""Displays for the four worked instances; numerical results come from cxai."""

import torch
from IPython.display import Markdown, display
from cxai.datasets.vehicles import CONCEPTS
from cxai.models.vehicles import PART_NAMES, CHANNEL_NAMES
from vehicle_view import rgb, map_panel


def show_tcav(m, x, label):
    row = m.explain(x)
    display(rgb(x))
    display(
        Markdown(
            f"**{label}** — Original logit {row['f']:.2f}"
            + (f", decoded logit {row['f_A']:.2f}" if m.extended else "")
        )
    )
    columns = ["Concept", "Distance", "Presence", "Sensitivity", "POS (original)"]
    values = [row["C"], row["c"], m.sensitivities(x), row["r"]]
    if m.extended:
        columns += ["IG (decoded)", "Relevance (decoded)"]
        values += [row["phi"], row["r_dec"]]
    lines = [columns, ["---"] * len(columns)]
    for i, name in enumerate(CONCEPTS):
        lines.append(
            [name]
            + [
                f"{float(v[i])+0.0:.2f}" if abs(v[i]) >= 0.005 else "0.00"
                for v in values
            ]
        )
    display(Markdown("\n".join("| " + " | ".join(line) + " |" for line in lines)))
    if m.extended:
        torch.testing.assert_close(m.alpha(row["concept_maps"]), row["c"])
        torch.testing.assert_close(m.alpha_attr(row["attribution_maps"]), row["phi"])
        torch.testing.assert_close(m.alpha_rel(row["relevance_maps"]), row["r_dec"])
        baseline = m.g(m.D(torch.zeros_like(row["C"])))
        torch.testing.assert_close(baseline + row["phi"].sum(), row["f_A"])
        display(map_panel(row, "Presence"))


def show_cbm(m, x, label):
    row = m.explain(x)
    torch.testing.assert_close(row["f"], row["f_A"])
    display(Markdown(f"**{label}** — Original and decoded logit {row['f']:.2f}"))
    lines = ["| Part | Concept logit | Sigmoid presence |", "|---|---:|---:|"]
    for part, logit, presence in zip(PART_NAMES, row["C"], row["c"]):
        lines.append(f"| {part} | {logit:g} | {presence:.2f} |")
    display(Markdown("\n".join(lines)))
    if m.extended:
        display(map_panel(row, "Presence", names=PART_NAMES))


def show_crp(m, x, label):
    row = m.explain(x)
    totals = m.alpha_attr(row["attribution_maps"])
    torch.testing.assert_close(totals, row["phi"])
    torch.testing.assert_close(totals.sum(), row["f"])
    display(Markdown(f"**{label}** — Selected logit {row['f']:.2f}"))
    lines = ["| Channel | Attribution | Sum over pixels |", "|---|---:|---:|"]
    for name, value, total in zip(CHANNEL_NAMES, row["phi"], totals):
        lines.append(f"| {name} | {value:g} | {total:g} |")
    display(Markdown("\n".join(lines)), map_panel(row, "", CHANNEL_NAMES))
