"""Run the numerical appendix example and the two ICE inventories on four generated RGB images."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cxai.components.spatial import spatial_mean
from cxai_demos.components import inventory
from cxai_demos.datasets.vehicles import CLASSES, CONCEPTS, dataset
from cxai_demos.report import explain
from cxai_demos.vehicle_figure import figure_errors, figure_explanation
from cxai_demos.vehicle_instances import extend_vehicle_ice, vehicle_ice


def scalars(row, keys):
    return {key: row[key].tolist() for key in keys}


def make_gallery(images, explanations) -> Image.Image:
    # Each map column has its own common display scale across the four inputs.
    columns = [
        "Input",
        "Wheels",
        "Pedals",
        "Helmet",
        "Wheel attr.",
        "Helmet attr.",
        "Wheel rel.",
        "Helmet rel.",
    ]
    page = Image.new("RGB", (880, 476), "white")
    pen = ImageDraw.Draw(page)
    pen.text((10, 8), "Vehicle classifier / ICE", fill="#222222")
    pen.text((150, 30), "Original ICE: coefficient masks", fill="#404040")
    pen.text(
        (462, 30), "Extension: motorcycle attribution and relevance", fill="#404040"
    )
    for j, name in enumerate(columns):
        pen.text((46 + 104 * j, 61), name, fill="black")

    def get_fields(result):
        return [
            *result["concept_maps"].unbind(-1),
            result["attribution_maps"][..., 0],
            result["attribution_maps"][..., 2],
            result["relevance_maps"][..., 0],
            result["relevance_maps"][..., 2],
        ]

    rows = [get_fields(result) for result in explanations]
    maxima = [max(float(v.abs().max()) for v in column) or 1 for column in zip(*rows)]
    for i, ((key, image), fields) in enumerate(zip(images.items(), rows)):
        y = 81 + 95 * i
        pen.text((10, y + 28), key, fill="black")
        page.paste(
            Image.fromarray((image.numpy() * 255).round().astype("uint8")), (46, y)
        )
        for j, (field, scale) in enumerate(zip(fields, maxima)):
            intensity = (field.numpy() / scale).clip(0, 1)[..., None]
            ink = np.array(
                [
                    (105, 63, 131),
                    (27, 123, 80),
                    (175, 63, 103),
                    (50, 84, 144),
                    (50, 84, 144),
                    (168, 84, 33),
                    (168, 84, 33),
                ][j]
            )
            rgb = (247 * (1 - intensity) + ink * intensity).round().astype("uint8")
            page.paste(Image.fromarray(rgb), (46 + 104 * (j + 1), y))
    pen.text(
        (10, 460),
        "Shared scale within each column. Full-resolution numeric maps for both logits are in maps.npz.",
        fill="#404040",
    )
    return page


def run(output: Path | None = None) -> dict:
    images = dataset()
    figure = [figure_explanation(x) for x in images.values()]
    report = {
        "concepts": CONCEPTS,
        "classes": CLASSES,
        "figure_errors": figure_errors(figure),
        "images": {},
    }
    maps = {}
    gallery_rows = []
    for (name, x), fig in zip(images.items(), figure):
        item = scalars(fig, ("z", "C", "c", "F", "F_A", "phi", "recovered", "r"))
        item.update(
            f=CLASSES[int(fig["F"].argmax())], f_A=CLASSES[int(fig["F_A"].argmax())]
        )
        record = {"figure": item, "ICE": {}}
        report["images"][name] = record
        for key in ("concept_maps", "attribution_maps", "relevance_maps"):
            maps[f"{name}/figure/{key}"] = fig[key].numpy()
        maps[f"{name}/RGB"] = x.numpy()
        for y, label in enumerate(CLASSES):
            ice = vehicle_ice(y)
            ice = extend_vehicle_ice(ice)
            result = explain(ice, x)
            masks = result["concept_maps"]
            record["ICE"][label] = {
                "original": scalars(
                    result,
                    (
                        "f",
                        "f_A",
                        "native_scores",
                        "native_relevance",
                        "phi",
                        "recovered",
                    ),
                ),
                "extended": scalars(result, ("c", "r")),
                "alternative_mean_presence": [
                    float(spatial_mean(v)) for v in masks.unbind(-1)
                ],
            }
            for key in (
                "z",
                "C",
                "reconstructed",
                "concept_maps",
                "attribution_maps",
                "relevance_maps",
            ):
                maps[f"{name}/ICE/{label}/{key}"] = result[key].numpy()
            if y == 1:
                gallery_rows.append(result)

    exemplar = vehicle_ice(0)
    report["inventory"] = {}
    for version, method in (
        ("original", exemplar),
        ("extended", extend_vehicle_ice(exemplar)),
    ):
        report["inventory"][version] = {
            slot: {
                "component": entry.implementation.__qualname__,
                **({"native_scale": True} if entry.native else {}),
            }
            if entry
            else None
            for slot, entry in inventory(method).items()
        }
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(output / "maps.npz", **maps)
        make_gallery(images, gallery_rows).save(output / "vehicles.png")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="directory for results.json, maps.npz and vehicles.png",
    )
    args = parser.parse_args()
    report = run(args.output)
    for name, result in report["images"].items():
        fig = result["figure"]
        print(f"{name}  {fig['F']} {fig['f']:10}  decoded {fig['F_A']} {fig['f_A']}")
    print(
        "Numerical appendix example errors:",
        {k: round(v, 3) for k, v in report["figure_errors"].items()},
    )
    if args.output:
        print(f"Explanations and component inventory saved in {args.output}")


if __name__ == "__main__":
    main()
