"""Generate inspectable ICE and MCD reference panels and local visual naming calls."""

import argparse
import json
from functools import lru_cache

from build_explorer import example_file
from cxai_demos.datasets import vehicles
from cxai_demos.language_agent import VisualNamer
from cxai_demos.index import VARIANTS
from cxai_demos.visual_naming import panel, photo_observations
from fit_photos import photo_models
from threadpoolctl import threadpool_limits

from cxai.agents import name_concepts


def name_group(inputs, images, methods, generate, *, context=True):
    def sheet(examples):
        return panel(images, examples, context=context)

    def identify(examples):
        return generate(sheet(examples))

    def run(method, route):
        blocks = name_concepts(method, inputs, identify, route=route, top_k=3)
        return [
            dict(
                label=b.label,
                panel=sheet(b.examples) if b.examples else None,
                references=[[e.key, e.score] for e in b.examples],
            )
            for b in blocks
        ]

    return dict(
        presence=run(next(iter(methods.values())), "presence"),
        attribution={
            target: run(method, "attribution") for target, method in methods.items()
        },
    )


def record(model, projector, method):
    vision = VisualNamer(model, projector)

    @lru_cache(maxsize=None)
    def generate(sheet, prompt=vision.prompt):
        result = vision([sheet], prompt=prompt)
        print("Name", repr(result), flush=True)
        return result

    inputs = vehicles.dataset()
    case = next(v for v in VARIANTS if v.id == method)
    models = {
        target: case.extend(case.for_image_class(target).make())
        for target in vehicles.CLASSES
    }
    drawings = name_group(inputs, inputs, models, generate)
    output = dict(prompt=vision.prompt, vehicles=drawings)
    if method == "ice":
        output.update(photo_prompt=vision.photos, photos=photo_names(generate, vision))
    vision.model.close()
    example_file("names", method).write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    )


def photo_names(generate, vision):
    inputs, images, models, _ = photo_models()
    photos = name_group(
        inputs,
        images,
        {t: m[1] for t, m in models.items()},
        lambda sheet: None,
        context=False,
    )
    for group in [photos["presence"], *photos["attribution"].values()]:
        for block in group:
            if block["panel"]:
                block["label"], block["observations"] = photo_observations(
                    block, lambda tile: generate(tile, vision.photos)
                )
    return photos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ice", "mcd"), default="ice")
    parser.add_argument("model")
    parser.add_argument("projector")
    args = parser.parse_args()
    with threadpool_limits(2):
        record(args.model, args.projector, args.method)
