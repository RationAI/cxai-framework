"""Reproduce the six independent reference readings for the counting CNN."""

import argparse
import json
from functools import lru_cache

import torch
from threadpoolctl import threadpool_limits

from build_explorer import WEB
from cxai.agents import name_concepts
from cxai_demos.language_agent import VisualNamer
from cxai_demos.shape_concepts import method_input, quadrants
from cxai_demos.triangle_count import fit, scenes
from cxai_demos.visual_naming import _tile, image_data, shape_consensus, TILE_PROMPT


def representative_tile(rgb, weights):
    """Keep the entire quadrant with the most localized evidence on colored pixels."""
    regions = quadrants(len(rgb))
    ink = (rgb < 0.96).any(-1)
    mass = torch.stack([weights[ink & (regions == i)].sum() for i in range(4)])
    if mass.max() <= 0:
        return None
    r, c = divmod(int(mass.argmax()), 2)
    n = len(rgb) // 2
    return _tile(rgb[r * n : (r + 1) * n, c * n : (c + 1) * n], 128, pixelated=True)


def references(method, images, ask):
    inputs = {k: method_input(method, x) for k, x in images.items()}
    ranked = name_concepts(method, inputs, lambda _: "", top_k=len(images))
    blocks = []
    for group in ranked:
        layouts, tiles, refs = set(), [], []
        for example in group.examples:
            # Consecutive pairs have identical layouts and differ only in diamond color.
            layout = (int(example.key[3:]) - 1) // 2
            if layout in layouts:
                continue
            tile = representative_tile(
                images[example.key].movedim(0, -1), example.weights
            )
            if tile is None:
                continue
            layouts.add(layout)
            tiles.append(tile)
            refs.append([example.key, example.score])
            if len(tiles) == 6:
                break
        answers = [ask(image_data(t)) for t in tiles]
        blocks.append(
            dict(
                label=shape_consensus(answers),
                references=refs,
                observations=answers,
                panel=image_data(torch.cat(tiles, 1)) if tiles else None,
                crop_prompt=TILE_PROMPT,
                consensus=True,
            )
        )
        print(refs, answers, blocks[-1]["label"], flush=True)
    return blocks


def record(paths):
    with threadpool_limits(2), torch.no_grad():
        frames = {f"ref{i+1}": x for i, x in enumerate(scenes(24, 53).images)}
        with torch.enable_grad():
            _, methods = fit()
        vision = VisualNamer(*paths)

        @lru_cache(maxsize=None)
        def ask(tile):
            return vision([tile], prompt=TILE_PROMPT)

        try:
            result = {}
            for key in ("ice", "mcd", "craft", "ace"):
                print(key, flush=True)
                result[key] = references(methods[key][1], frames, ask)
            (WEB / "representatives.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n"
            )
        finally:
            vision.model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vision", nargs=2, required=True, metavar=("MODEL", "PROJECTOR")
    )
    record(parser.parse_args().vision)
