"""Render the existing explanation fields on the input used for inference."""

import base64
from html import escape
from io import BytesIO

import numpy as np
from IPython.display import HTML
from PIL import Image, ImageDraw

from cxai.datasets import graphs, text, vehicles
from cxai.models.vehicles import CHANNEL_NAMES, PART_NAMES


def concept_names(case, k):
    named = {
        "ice": vehicles.CONCEPTS,
        "tcav": vehicles.CONCEPTS,
        "crp": CHANNEL_NAMES,
        "cbm-logits": PART_NAMES,
        "axbench": text.CONCEPTS,
        "cbllm-gen": text.CONCEPTS,
    }
    return named.get(case.id, tuple(f"Concept {i + 1}" for i in range(k)))


def _png(image, label, width):
    stream = BytesIO()
    image.save(stream, format="PNG")
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    return f'<img alt="{escape(label, quote=True)}" width="{width}" src="data:image/png;base64,{encoded}">'


def _tint(rgb, field, peak):
    """Zero leaves the input visible. Sign determines hue and magnitude determines opacity."""
    alpha = 0.78 * np.abs(field)[..., None] / (peak or 1.0)
    ink = np.where(field[..., None] < 0, [228, 87, 30], [40, 105, 235])
    return np.rint((1 - alpha) * rgb + alpha * ink).astype("uint8")


def _field_array(field, shape):
    if field is None:
        return np.zeros(shape)
    values = field.detach().cpu().numpy()
    if values.shape != shape:
        raise ValueError(
            f"localization shape {values.shape} differs from input grid {shape}"
        )
    return values


def _draw_input(domain, x, field=None, peak=1.0, label="Input"):
    if domain == "vehicles":
        image, mask = x if isinstance(x, tuple) else (x, None)
        rgb = image.detach().cpu().numpy() * 255
        if mask is not None:
            rgb = np.where(
                mask.cpu().numpy()[..., None].astype(bool), rgb, 0.2 * rgb + 0.8 * 255
            )
        values = _field_array(field, rgb.shape[:2])
        return _png(Image.fromarray(_tint(rgb, values, peak)), label, 150)
    if domain == "text":
        values = _field_array(field, (len(x),))
        colors = _tint(np.array([245, 245, 245]), values, peak)
        spans = []
        for token, color, value in zip(x, colors, values, strict=True):
            rgb = ",".join(map(str, color))
            number = f"<br><small>{value:.3g}</small>" if field is not None else ""
            spans.append(
                f'<span style="display:inline-block;text-align:center;padding:3px 6px;'
                f'background:rgb({rgb});color:#18202a">{escape(token)}{number}</span>'
            )
        return " ".join(spans)
    graph = x.graph if isinstance(x, graphs.NodeQuery) else x
    n = len(graph.markers)
    positions = x.positions if isinstance(x, graphs.NodeQuery) else range(n)
    values = np.empty(n)
    values[list(positions)] = _field_array(field, (n,))
    colors = _tint(np.array([245, 245, 245]), values, peak)
    picture = Image.new("RGB", (52 * n, 76), "white")
    pen = ImageDraw.Draw(picture)
    for u, v in graph.edges:
        pen.line((26 + 52 * u, 30, 26 + 52 * v, 30), fill="gray", width=2)
    for i, marker in enumerate(graph.markers):
        cx = 26 + 52 * i
        selected = isinstance(x, graphs.NodeQuery) and x.node == i
        pen.ellipse(
            (cx - 13, 17, cx + 13, 43),
            fill=tuple(colors[i]),
            outline="black",
            width=3 if selected else 1,
        )
        pen.text((cx, 30), str(i), anchor="mm", fill="black")
        if marker:
            pen.ellipse((cx - 3, 6, cx + 3, 12), fill="black")
        if field is not None:
            pen.text((cx, 55), f"{values[i]:.3g}", anchor="mm", fill="black")
    return _png(picture, label, picture.width)


def render_review(case, x, published, extended, concept=None):
    """Compare both explanations for every concept, or just the requested index."""
    names = concept_names(case, extended["c"].shape[-1])
    if concept is not None and not 0 <= concept < len(names):
        raise ValueError(f"choose a concept index between 0 and {len(names)-1}")
    rows = (published, extended)
    note = ""
    if case.domain == "graphs":
        note = "Dot above a node = marked input feature."
        if isinstance(x, graphs.NodeQuery):
            note += f" Bold outline = prediction target (node {x.node})."
    elif case.id == "hu-mcd":
        note = "The designated input segment is shown in full color."

    score = (
        "Bicycle logit"
        if case.id in {"ice", "cbm-logits", "tcav", "crp"}
        else "Original prediction"
    )
    head = (
        f"<h3>{escape(case.name)}</h3>{_draw_input(case.domain, x)}"
        f"<p>{escape(note)} {score}: {_number(published['f'])}.</p>"
    )
    cells = [
        "<table><thead><tr><th></th><th>Published</th><th>Extended</th></tr></thead><tbody>"
    ]
    if any("f_A" in r for r in rows):
        cells.append("<tr><th>Decoded prediction</th>")
        for r in rows:
            value = _number(r["f_A"]) if "f_A" in r else "Unspecified"
            cells.append(f"<td>{value}</td>")
        cells.append("</tr>")
    indices = range(len(names)) if concept is None else (concept,)
    for index in indices:
        cells.append(f'<tr><th colspan="3"><h4>{escape(names[index])}</h4></th></tr>')
        cells.extend(_concept_rows(case, x, rows, index))
    return HTML(
        head
        + "".join(cells)
        + "</tbody></table><p>Blue marks positive values, orange marks "
        "negative values. Each localization type uses the same scale across concepts and columns.</p>"
    )


def _number(v):
    return ", ".join(f"{float(t):.3g}" for t in v.flatten())


def _concept_rows(case, x, rows, concept):
    cells = []
    for key, label in (
        ("c", "Concept presence"),
        ("phi", "Attribution"),
        ("r", "Relevance"),
        ("r_dec", "Attribution-based relevance"),
        ("native_relevance", "Native relevance"),
    ):
        if not any(key in r for r in rows):
            continue
        cells.append(f"<tr><th>{label}</th>")
        for r in rows:
            if key not in r:
                cells.append("<td>Unspecified</td>")
                continue
            value = r[key][..., concept]
            cells.append(
                f"<td>{_number(value)} <small>{escape(r.target_label(key))}</small></td>"
            )
        cells.append("</tr>")
    for key, label in (
        ("native_maps", "Native concept response"),
        ("concept_maps", "Concept localization"),
        ("attribution_maps", "Attribution localization"),
        ("relevance_maps", "Relevance localization"),
    ):
        fields = [r.get(key) for r in rows]
        if all(v is None for v in fields):
            continue
        structured = key == "attribution_maps" and case.id == "dcr"
        for component in range(2 if structured else 1):
            values = [
                v[..., component, :] if structured and v is not None else v
                for v in fields
            ]
            peak = max(float(v.abs().max()) for v in values if v is not None)
            heading = label + (
                (" · literal truth", " · relevance gate")[component]
                if structured
                else ""
            )
            cells.append(
                f"<tr><th>{heading}<br><small>peak |value| {peak:.3g}</small></th>"
            )
            for r, field in zip(rows, values, strict=True):
                if field is None:
                    cells.append("<td>Unspecified</td>")
                else:
                    panel = _draw_input(
                        case.domain, x, field[..., concept], peak, heading
                    )
                    cells.append(
                        f"<td>{panel}<br><small>{escape(r.target_label(key))}</small></td>"
                    )
            cells.append("</tr>")
    return cells
