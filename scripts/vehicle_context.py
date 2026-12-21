"""Generate vehicle names from the strongest example and a wider context crop."""

import argparse
import json
from functools import lru_cache

import torch

from build_explorer import WEB
from cxai.agents import name_concepts
from cxai_demos.datasets import vehicles
from cxai_demos.index import VARIANTS
from cxai_demos.language_agent import VisualNamer
from cxai_demos.visual_naming import image_data, _tile

PROMPT = (
    "Name the specific part marked in pink. The right view shows the same part in context. "
    "Reply with the part name only, under four words."
)


def context_panel(images, example):
    rgb = images[example.key].float()
    weights = example.weights
    active = (weights >= 0.5 * weights.max()).nonzero()
    a, b = (active.amin(0) - 2).clamp_min(0).tolist()
    c, d = (active.amax(0) + 3).tolist()
    c, d = min(c, len(rgb)), min(d, rgb.shape[1])
    view = rgb.clone()
    view[a:c, [b, d - 1]] = view[[a, c - 1], b:d] = rgb.new_tensor([1, 0, 0.65])
    crop = rgb[max(0, a - 9) : c + 9, max(0, b - 9) : d + 9]
    return image_data(
        torch.cat([_tile(t, 224, pixelated=True) for t in (view, crop)], 1)
    )


def record(ask):
    images = vehicles.dataset()
    results = {}
    for key in ("ice", "mcd"):
        variant = next(v for v in VARIANTS if v.id == key)
        method = variant.extend(variant.for_image_class(vehicles.CLASSES[0]).make())

        def name(examples):
            return ask(context_panel(images, examples[0]), PROMPT)

        results[key] = [
            dict(
                label=item.label,
                references=[[e.key, e.score] for e in item.examples],
                panel=context_panel(images, item.examples[0])
                if item.examples
                else None,
                crop_prompt=PROMPT,
            )
            for item in name_concepts(method, images, name, top_k=1)
        ]
    (WEB / "vehicle-context.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vision", nargs=2, required=True, metavar=("MODEL", "PROJECTOR")
    )
    vision = VisualNamer(*parser.parse_args().vision)

    @lru_cache(None)
    def ask(panel, prompt):
        return vision([panel], prompt=prompt)

    try:
        record(ask)
    finally:
        vision.model.close()
