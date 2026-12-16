"""Render the existing explanation fields on the input used for inference."""

import base64
from html import escape
from io import BytesIO

import numpy as np
from IPython.display import HTML, display
from PIL import Image, ImageDraw

from cxai import explain
from cxai_demos.datasets import graphs, text, vehicles
from cxai_demos.index import masked_image
from cxai_demos.models.vehicles import CHANNEL_NAMES, PART_NAMES, spatial_parts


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


_POSITIVE = (40, 105, 235)  # blue
_NEGATIVE = (200, 0, 35)  # red


def _map_legend():
    return (
        f"<p><span style='color:rgb{_POSITIVE}'>■</span> + Positive (blue) &nbsp; "
        f"<span style='color:rgb{_NEGATIVE}'>■</span> − Negative (red). "
        "Zero has no tint.</p>"
    )


def _tint(rgb, field, peak):
    """Zero leaves the input visible. Sign determines hue and magnitude determines opacity."""
    alpha = 0.78 * np.abs(field)[..., None] / (peak or 1.0)
    ink = np.where(field[..., None] < 0, _NEGATIVE, _POSITIVE)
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


def render_review(case, x, original, extended, concept=None, *, expand=True):
    """Compare both explanations for every concept, or just the requested index."""
    names = concept_names(case, extended["c"].shape[-1])
    if concept is not None and not 0 <= concept < len(names):
        raise ValueError(f"choose a concept index between 0 and {len(names)-1}")
    rows = (original, extended)
    note = ""
    if case.domain == "graphs":
        note = "Dot above a node = marked input feature."
        if isinstance(x, graphs.NodeQuery):
            note += f" Bold outline = prediction target (node {x.node})."
    elif case.id == "hu-mcd":
        note = "The designated input segment is shown in full color."

    score = _score_name(case)
    if case.domain == "vehicles":
        target = case.image_class or vehicles.CLASSES[0]
        if case.id == "face":
            score = "Class probabilities (" + ", ".join(vehicles.CLASSES) + ")"
            note = f"The extension explains the {target} probability."
        else:
            score = f"{target} {score.lower()}"
    elif case.domain == "text":
        target = case.text_target or text.TARGETS[0]
        score += f" for ‘{target}’"
        if case.id == "classifsae":
            note = "Extended attributions use zero surrounding states."
    head = (
        f"<h3>{escape(case.name)}</h3>{_draw_input(case.domain, x)}"
        f"<p>{escape(note)} {score}: {_number(original['f'])}.</p>"
    )
    cells = [
        "<table><thead><tr><th></th><th>Original</th><th>Extended</th></tr></thead><tbody>"
    ]
    for key, label in (
        ("f_A", "Decoded prediction"),
        ("recovered", "Recovered prediction"),
    ):
        if any(key in r for r in rows):
            cells.append(f"<tr><th>{label}</th>")
            for r in rows:
                value = _number(r[key]) if key in r else "Unspecified"
                cells.append(f"<td>{value}</td>")
            cells.append("</tr>")
    indices = range(len(names)) if concept is None else (concept,)
    for index in indices:
        cells.append(f'<tr><th colspan="3"><h4>{escape(names[index])}</h4></th></tr>')
        cells.extend(_concept_rows(case, (x, x), rows, index))
    fields = (
        _map_legend()
        + "".join(cells)
        + "</tbody></table><p>Each localization type uses the same scale across concepts and columns.</p>"
    )
    return HTML(head + _panel("Explanation by concept", fields, expand))


def _panel(title, content, expand):
    state = " open" if expand else ""
    return f"<details{state}><summary>{title}</summary>{content}</details>"


def _evaluate(case, x):
    original = case.make()
    extended = case.extend(original)
    reports = tuple(
        explain(method, x, allow_undefined_maps=True) for method in (original, extended)
    )
    return original, extended, reports


def _show_inventory(case, original, extended, expand):
    before = original.inventory()
    rows = ["<table><tr><th>Component</th><th>Original</th><th>Extended</th></tr>"]

    def describe(item):
        if not item:
            return "—"
        label = escape(item.key)
        if item.native_scale:
            label += " (native)"
        return label

    for slot, entry in extended.inventory().items():
        previous = before.get(slot)
        if not entry and not previous:
            continue
        label = describe(entry)
        if entry is not previous:
            change = "changed" if previous else "added"
            label = f"<strong>{label}</strong> ({change})"
        rows.append(
            f"<tr><th>{escape(slot)}</th><td>{describe(previous)}</td><td>{label}</td></tr>"
        )
    rows.append("</table>")
    paper = f'<a href="{escape(case.paper, quote=True)}">{escape(case.name)} paper</a>'
    display(HTML(paper + _panel("Framework components", "".join(rows), expand)))


def review(case, x=None, *, expand=False):
    """Show the original and extended versions for one configured target."""
    if x is None:
        x = case.sample()
    original, extended, reports = _evaluate(case, x)
    _show_inventory(case, original, extended, expand)
    display(render_review(case, x, *reports, expand=expand))
    return reports


def _score_name(case):
    if case.id in {"axbench", "cbllm-gen"}:
        return "Next-token logit"
    return {
        "cbm-zero": "Centered logit",
        "face": "Class probability",
        "dcr": "Class truth degree",
        "pipnet": "Class evidence",
        "prototree": "Class probability",
    }.get(case.id, "Class logit")


def _named_input(dataset, key):
    samples = dataset()
    if key not in samples:
        raise ValueError(f"unknown input {key!r}; choose from {tuple(samples)}")
    return samples[key]


def compare_targets(case, x=None, *, prefix_key="into", nodes=(1, 2), expand=False):
    """Compare targets on a dataset key or a supplied input. With no input, use the demo default."""
    if case.domain == "vehicles":
        if isinstance(x, str):
            x = _named_input(vehicles.dataset, x)
        if x is None:
            x = case.sample()
        if case.id == "hu-mcd" and not isinstance(x, tuple):
            x = masked_image(x)
        choices = [(name, case.for_image_class(name), x) for name in vehicles.CLASSES]
    elif case.domain == "text":
        if x is None:
            x = _named_input(text.dataset, prefix_key)
        elif isinstance(x, str):
            x = text.dataset().get(x, text.tokenize(x))
        choices = [(name, case.for_text(name, tokens=x), x) for name in text.TARGETS]
    else:
        if isinstance(x, str):
            x = _named_input(graphs.dataset, x)
        if x is None:
            x = case.sample()
        if case.id != "gcexplainer":
            return {"Graph score": review(case, x, expand=expand)}
        graph = x.graph if isinstance(x, graphs.NodeQuery) else x
        if len(nodes) != 2 or nodes[0] == nodes[1]:
            raise ValueError("choose two different graph nodes")
        choices = [(f"Node {i}", case, graphs.NodeQuery(graph, i)) for i in nodes]

    reports = {}
    for name, configured, sample in choices:
        original, extended, pair = _evaluate(configured, sample)
        if not reports:
            _show_inventory(configured, original, extended, expand)
        reports[name] = pair

    inputs = [sample for _, _, sample in choices]
    target_headers = "".join(f'<th scope="col">{escape(name)}</th>' for name in reports)
    headers = "<tr><th></th>" + target_headers + "</tr>"
    overview = [f"<h3>{escape(case.name)}</h3>"]
    if case.id != "gcexplainer":
        overview.append(_draw_input(case.domain, inputs[0]))
    if case.id in {
        "tcav",
        "ace",
        "car",
        "cbm-zero",
        "dn-cbm",
        "labo",
        "selective-cbm",
        "senn",
    }:
        height, width = spatial_parts(inputs[0]).shape[:2]
        overview.append(
            f"<p>The extension tests each tile of a {height} × {width} grid "
            "by removing it from the image and inserting it into a blank image.</p>"
        )
    elif case.id == "cbm-logits":
        height, width = spatial_parts(inputs[0]).shape[:2]
        overview.append(
            f"<p>Concept localization grid: {height} × {width}. "
            "The calibrated mean-logit readout recovers each part’s presence.</p>"
        )
    elif case.id in {"ice", "protopnet", "protopool", "prototree", "pipnet", "crp"}:
        grid = next(iter(reports.values()))[0]["z"].shape[:2]
        if len(grid) == 2:
            overview.append(f"<p>Feature grid: {grid[0]} × {grid[1]}.</p>")
    overview.append("<table><thead>" + headers + "</thead><tbody>")
    if case.id == "gcexplainer":
        overview.append(
            "<tr><th>Designated node</th>"
            + "".join(
                f"<td>{_draw_input(case.domain, sample)}</td>" for sample in inputs
            )
            + "</tr>"
        )
    versions = ("Original", "Extended")
    pairs = list(reports.values())
    for key, version, label in (
        ("f", 0, _score_name(case)),
        ("f_A", 0, "Decoded prediction · Original"),
        ("f_A", 1, "Decoded prediction · Extended"),
        ("recovered", 0, "Recovered prediction · Original"),
        ("recovered", 1, "Recovered prediction · Extended"),
    ):
        if not any(key in pair[version] for pair in pairs):
            continue
        cells = []
        for i, pair in enumerate(pairs):
            value = pair[version].get(key)
            if value is not None and key != "recovered" and case.id == "face":
                value = value[
                    i
                ]  # The original and decoded outputs are full distributions.
            number = _number(value) if value is not None else "Unspecified"
            cells.append(f"<td>{number}</td>")
        overview.append(f"<tr><th>{label}</th>" + "".join(cells) + "</tr>")
    overview.append("</tbody></table>")
    if case.id in {"mlp-sae", "classifsae", "cbllm-gen", "pcbm-h"}:
        overview.append(
            "<p>The extension fixes auxiliary information at its reference value when computing attributions.</p>"
        )
    names = concept_names(case, pairs[0][1]["c"].shape[-1])
    fields = [_map_legend(), "<table><thead>" + headers + "</thead><tbody>"]
    all_rows = [r for pair in pairs for r in pair]
    for i, name in enumerate(names):
        fields.append(
            f"<tr><th><h4>{escape(name)}</h4></th>" + target_headers + "</tr>"
        )
        for v, version in enumerate(versions):
            rows = [pair[v] for pair in pairs]
            fields.extend(
                _concept_rows(
                    case, inputs, rows, i, version=version, scale_rows=all_rows
                )
            )
    fields.append(
        "</tbody></table><p>Each localization type shares one scale across both targets, versions and all concepts.</p>"
    )
    display(
        HTML(
            "".join(overview)
            + _panel("Explanation by concept", "".join(fields), expand)
        )
    )
    return reports


def _number(v):
    return ", ".join(f"{float(t):.3g}" for t in v.flatten())


def _concept_rows(case, inputs, rows, concept, *, version="", scale_rows=None):
    cells = []
    version_label = f"<br><small>{version}</small>" if version else ""
    for key, label in (
        ("c", "Concept presence"),
        ("native_scores", "Native activation"),
        ("original_relevance", "Original relevance"),
        ("phi", "Attribution"),
        ("r", "Relevance"),
        ("r_dec", "Attribution-based relevance"),
        ("native_relevance", "Native relevance"),
    ):
        if not any(key in r for r in rows):
            continue
        cells.append(f"<tr><th>{label}{version_label}</th>")
        for r in rows:
            if key not in r:
                cells.append("<td>Unspecified</td>")
                continue
            value = r[key][..., concept]
            if key == "phi" and case.id == "senn" and value.numel() == 2:
                description = (
                    f"response {_number(value[0])}, weight {_number(value[1])}"
                )
            else:
                description = _number(value)
            cells.append(f"<td>{description}</td>")
        cells.append("</tr>")
    for key, label in (
        ("native_maps", "Native concept response"),
        ("concept_maps", "Concept localization"),
        ("attribution_maps", "Attribution localization"),
        ("relevance_maps", "Relevance localization"),
    ):
        fields = [r.get(key) for r in rows]
        if all(v is None for v in fields) and not any(
            key in r.undefined_maps for r in rows
        ):
            continue
        values = fields
        scale = fields if scale_rows is None else [r.get(key) for r in scale_rows]
        peak = max((float(v.abs().max()) for v in scale if v is not None), default=0.0)
        heading = label
        cells.append(
            f"<tr><th>{heading}{version_label}<br><small>peak |value| {peak:.3g}</small></th>"
        )
        for r, field, x in zip(rows, values, inputs, strict=True):
            if field is None:
                reason = r.undefined_maps.get(key)
                message = (
                    f"Full localization unavailable: {escape(reason)}"
                    if reason
                    else "Unspecified"
                )
                cells.append(f"<td>{message}</td>")
            else:
                panel = _draw_input(case.domain, x, field[..., concept], peak, heading)
                cells.append(f"<td>{panel}</td>")
        cells.append("</tr>")
    return cells
