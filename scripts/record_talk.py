"""Record the color intervention with localized concept names and numerical evidence."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import torch

from cxai_demos.kandinsky_pairs import fit, localizations, scenes, tiles, methods
from cxai_demos.spatial_agent import compose_spatial, spatial_evidence
from cxai.agents.verbalization import additive_reference
from cxai_demos.language_agent import LocalAgent, VisualNamer
from cxai_demos.visual_naming import image_data

OUT = Path(__file__).resolve().parents[1] / "examples/web/talk/agents.json"
NAME = "Name the repeated shape. Answer with only its color and singular shape name in two words. Omit counts."


def references(images, maps):
    # Equal binary presences tie. Take the first three distinct localized examples.
    patches = tiles(images).reshape(len(images), 4, 3, 24, 24)
    rows, keys = [], []
    for i in maps.amax((-1, -2)).argsort(descending=True, stable=True).tolist():
        mask = maps[i].flatten().bool()
        if not mask.any():
            break
        row = torch.cat(list(patches[i, mask]), dim=2)
        if not any(torch.equal(row, other) for other in rows):
            rows.append(row)
            keys.append(i)
        if len(rows) == 3:
            break
    if not rows:
        raise ValueError("No positive references")
    panel = torch.cat(rows, dim=1).repeat_interleave(6, 1).repeat_interleave(6, 2)
    return dict(
        image=image_data(panel.permute(1, 2, 0)),
        indices=keys,
        presence=maps[keys].amax((-1, -2)).tolist(),
        masks=maps[keys].tolist(),
        question=NAME,
    )


def visual_calls(vision, refs):
    for axis, ref in refs.items():
        ref["raw"] = vision([ref["image"]], prompt=ref["question"])
        print(axis, ref["raw"], flush=True)


def inputs():
    net, heads, train = fit()
    with torch.no_grad():
        test = scenes(256, 20).images[2:4]
        maps = localizations(net, train.images)
        support = localizations(net, test)
        cases = {}
        for model, weights in heads.items():
            for method, (obj, axes) in methods(
                net, weights, train.images[train.matches & ~train.purple]
            ).items():
                for j, color in enumerate(("orange", "purple")):
                    values = obj.attributions(test[j])
                    case = spatial_evidence(
                        axes.tolist(), values, support[j, axes], additive_reference(obj)
                    )
                    cases[f"{model}-{method}-{color}"] = case
        keys = sorted({int(t["key"]) for c in cases.values() for t in c["terms"]})
        refs = {str(i): references(train.images, maps[:, i]) for i in keys}
        # One detected example per axis for the side-by-side vocabulary slide.
        panels = [references(train.images, maps[:, i])["image"] for i in range(5)]
        return refs, cases, panels


def record(refs, cases, panels, agent):
    names = {axis: ref["raw"] for axis, ref in refs.items()}
    call = lru_cache(None)(agent)
    for k, c in cases.items():
        c["full"] = compose_spatial(c, names, call)
        if len(c["terms"]) > 1:
            c["first"] = compose_spatial(c, names, call, limit=1)
        print(k, c["full"]["writer"]["raw"], flush=True)
    OUT.write_text(
        json.dumps(
            dict(refs=refs, cases=cases, panels=panels), indent=2, ensure_ascii=False
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("projector")
    args = parser.parse_args()
    torch.set_num_threads(2)
    refs, cases, panels = inputs()
    vision = VisualNamer(args.model, args.projector)
    try:
        visual_calls(vision, refs)
    finally:
        vision.model.close()
    agent = LocalAgent(args.model)
    try:
        record(refs, cases, panels, agent)
    finally:
        agent.model.close()
