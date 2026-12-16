"""RGB inputs and spatial explanations shared by the vehicle notebooks."""

import numpy as np
from PIL import Image, ImageDraw

from cxai_demos.datasets.vehicles import CONCEPTS


def rgb(x):
    return Image.fromarray((x.numpy() * 255).round().astype("uint8"))


def gallery(images):
    panel = Image.new("RGB", (4 * 112, 100), "white")
    pen = ImageDraw.Draw(panel)
    for index, (name, x) in enumerate(images.items()):
        panel.paste(rgb(x), (index * 112, 0))
        pen.text((index * 112, 76), name, fill="black")
    return panel


def map_panel(result, concept_label, names=CONCEPTS):
    fields = [
        (label, result[key])
        for label, key in (
            (concept_label, "concept_maps"),
            ("Attribution", "attribution_maps"),
            ("Relevance", "relevance_maps"),
        )
        if key in result
    ]
    panel = Image.new("RGB", (100 * (1 + len(names)), 20 + 83 * len(fields)), "white")
    pen = ImageDraw.Draw(panel)
    for i, label in enumerate(names):
        pen.text((100 + 100 * i, 1), label, fill="black")
    for j, (label, values) in enumerate(fields):
        top = 20 + 83 * j
        pen.text((3, top + 28), label, fill="black")
        peak = float(values.abs().max()) or 1
        for i, field in enumerate(values.unbind(-1)):
            a = field.numpy()[..., None] / peak
            color = np.where(a >= 0, [48, 96, 155], [190, 86, 54])
            pixels = 245 + np.abs(a) * (color - 245)
            panel.paste(
                Image.fromarray(pixels.round().astype("uint8")), (100 + 100 * i, top)
            )
    return panel
