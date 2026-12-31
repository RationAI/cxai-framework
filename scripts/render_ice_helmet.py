"""Render the four ICE helmet panels for the introductory figure into the given directory."""

import argparse
from pathlib import Path

import numpy as np
from cxai_demos.datasets import vehicles
from cxai_demos.report import explain
from cxai_demos.vehicle_instances import extend_vehicle_ice, vehicle_ice
from PIL import Image, ImageDraw

from cxai.components.spatial import spatial_mean


def field_panel(field, peak, color, *, grid=None):
    """Render a pixel field on white using the supplied scale."""
    strength = field.detach().numpy()[..., None] / peak
    rgb = np.rint(255 + strength * (np.asarray(color) - 255)).astype("uint8")
    panel = Image.fromarray(rgb)
    if grid:
        draw = ImageDraw.Draw(panel)
        rows, cols = grid
        for i in range(1, cols):
            col = i * panel.width // cols
            draw.line((col, 0, col, panel.height - 1), fill="#e1e5e8")
        for i in range(1, rows):
            row = i * panel.height // rows
            draw.line((0, row, panel.width - 1, row), fill="#e1e5e8")
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    x = vehicles.dataset()["x3"]
    helmet = vehicles.CONCEPTS.index("Helmet")
    Image.fromarray((x.numpy() * 255).round().astype("uint8")).save(
        directory / "ice-input.png"
    )
    fields = []
    for y, target in enumerate(vehicles.CLASSES):
        method = vehicle_ice(y)
        original = explain(method, x)
        grid = original["z"].shape[:2]
        mask = original["concept_maps"][..., helmet]
        extension = explain(extend_vehicle_ice(method), x)
        field = extension["attribution_maps"][..., helmet]
        np.testing.assert_allclose(field.sum(), original["phi"][helmet])
        fields.append(field)
        if y == 0:
            field_panel(mask, 1, (52, 112, 145)).save(directory / "ice-helmet-mask.png")
        method = extend_vehicle_ice(method, alpha=spatial_mean)
        print(
            target,
            "attribution",
            float(field.sum()),
            "presence",
            float(extension["c"][helmet]),
            "coverage",
            float(method.presences(x)[helmet]),
        )
    peak = max(float(field.max()) for field in fields)
    for target, field in zip(vehicles.CLASSES, fields, strict=True):
        field_panel(field, peak, (119, 68, 128), grid=grid).save(
            directory / f"ice-helmet-{target.lower()}.png"
        )


if __name__ == "__main__":
    main()
