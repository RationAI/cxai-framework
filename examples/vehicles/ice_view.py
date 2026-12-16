"""Presentation helpers for the ICE notebook. All scores and maps come from cxai."""

from cxai_demos.datasets.vehicles import CONCEPTS
from IPython.display import Markdown, display
from vehicle_view import map_panel, rgb

from cxai import explain
from cxai.catalogue.definitions import definition_of


def show_ice(ice, x, label):
    version = "Extended ICE" if ice.extended else "Published ICE"
    result = explain(ice, x)
    display(Markdown(f"**{label} logit · {version}**"), rgb(x))
    display(
        Markdown(
            f"Original logit **{result['f'].item():g}** · decoded logit **{result['f_A'].item():g}** · "
            f"intercept **{ice.g.bias:g}**"
        )
    )
    columns = ["Concept", "Coefficient mean", "Class weight", "Contribution"]
    data = zip(
        CONCEPTS, result["C"].mean(dim=(0, 1)), ice.phi.class_weights, result["phi"]
    )
    rows = [[name, f"{v:g}", f"{weight:g}", f"{a:g}"] for name, v, weight, a in data]
    if "c" in result:
        columns += [f"Presence ({definition_of(ice.alpha).abbreviation})", "Relevance"]
        for row, c, r in zip(rows, result["c"], result["r"]):
            row += [f"{c:.3f}", f"{r:.3f}"]
    display(
        Markdown(
            "\n".join(
                "| " + " | ".join(row) + " |"
                for row in [columns, ["---"] * len(columns), *rows]
            )
        )
    )
    display(map_panel(result, "ICE mask"))
