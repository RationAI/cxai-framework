"""Small labelled path drawings used by the graph notebook."""

from html import escape
from IPython.display import SVG, display


def draw(graph, nodes, target, values, title):
    """Retain the graph's node IDs and edges in a graph or an induced neighborhood."""
    nodes = sorted(nodes)
    xs = {v: 48 + 76 * i for i, v in enumerate(nodes)}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{max(380, 8*len(title)+20, 76*len(nodes)+24)}" height="104">',
        f'<title>{escape(title)}</title><text x="8" y="16">{escape(title)}</text>',
    ]
    for u, v in graph.edges:
        if u in xs and v in xs:
            parts.append(
                f'<path d="M{xs[u]} 52 H{xs[v]}" stroke="#566679" stroke-width="2"/>'
            )
    for v in nodes:
        value = values[v]
        color = "#c8e9dc" if value > 0 else "#f2cabe" if value < 0 else "#fafafa"
        width = 3 if v == target else 1
        parts.extend(
            [
                f'<circle cx="{xs[v]}" cy="52" r="15" fill="{color}" stroke="#29394b" stroke-width="{width}"/>',
                f'<text x="{xs[v]}" y="57" text-anchor="middle">{v}</text>',
                f'<text x="{xs[v]}" y="88" text-anchor="middle">{value:.2f}</text>',
            ]
        )
    display(SVG("".join(parts) + "</svg>"))
