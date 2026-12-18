"""Kandinsky inputs for the meeting. Every layout has a paired diamond swap."""

import torch

from cxai.verbalization import additive_reference
from cxai_demos.kandinsky_pairs import (
    PALETTE,
    TILE,
    fit,
    localizations,
    methods,
    predict_parts,
    scenes,
)
from cxai_demos.spatial_agent import CORNERS, spatial_evidence
from cxai_demos.visual_naming import image_data
from record_talk import references

# One prompt for every unnamed visual concept. Named concepts keep their labels.
NAME = (
    "Name the repeated shape. Answer with only the color names followed by the singular "
    "shape name. For example, green square or pink and green square. Omit counts."
)
LAYOUTS = {"": 2, "red-": 32, "split-": 4, "mixed-": 86}
COLORS = ("orange", "purple")


def interventions(test, idx, net, heads):
    """Change one triangle at a time, keeping the other pixels fixed."""
    original = test.images[idx]
    variants = [original]
    edits = ["Original"]
    for cell in (test.tiles[idx] < 2).nonzero().flatten().tolist():
        old = int(test.tiles[idx, cell])
        new = 1 - old
        row, col = divmod(cell, 2)
        changed = original.clone()
        y, x = row * TILE, col * TILE
        tile = changed[y : y + TILE, x : x + TILE]
        tile[torch.isclose(tile, PALETTE[old]).all(-1)] = PALETTE[new]
        variants.append(changed)
        color = ("red", "blue")[new]
        edits.append(f"{CORNERS[cell].capitalize()} triangle turns {color}")
    features = predict_parts(net, torch.stack(variants)).sum(1)
    scores = {key: (features @ weights).tolist() for key, weights in heads.items()}
    return [
        dict(
            image=image_data(image),
            edit=edits[i],
            pair=("Red pair", "Blue pair", "Mixed pair")[int(features[i, :3].argmax())],
            matches=bool(test.matches[idx]) if i == 0 else not bool(test.matches[idx]),
            scores={key: values[i] for key, values in scores.items()},
        )
        for i, image in enumerate(variants)
    ]


def inputs():
    # Match the recording environment, including CPU reduction order in the fit.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        net, heads, train = fit()
        return assemble(net, heads, train)
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def assemble(net, heads, train):
    test = scenes(256, 20)
    reference = train.images[train.matches & ~train.purple]
    models = {k: methods(net, w, reference) for k, w in heads.items()}
    support = localizations(net, train.images)
    refs = {
        str(i): dict(references(train.images, support[:, i]), question=NAME)
        for i in range(5)
    }
    # The two matching-pair detectors are mutually exclusive. Group their
    # attributions and their spatial support before selecting naming examples.
    refs["5"] = dict(references(train.images, support[:, :2].sum(1)), question=NAME)
    cases, checks, labels, swaps = {}, {}, {}, {}
    for prefix, start in LAYOUTS.items():
        for offset, color in enumerate(COLORS):
            key = prefix + color
            idx = start + offset
            image = test.images[idx]
            masks = localizations(net, image[None])[0]
            checks[key] = interventions(test, idx, net, heads)
            original = checks[key][0]
            label = {"split-": "Mixed 1", "mixed-": "Mixed 2"}.get(
                prefix, original["pair"]
            )
            labels[key] = f"{label}, {color} diamond"
            swaps[key] = prefix + COLORS[1 - offset]
            for model, explainers in models.items():
                for method, (obj, axes) in explainers.items():
                    case = spatial_evidence(
                        axes.tolist(),
                        obj.attributions(image),
                        masks[axes],
                        additive_reference(obj),
                    )
                    case.update(
                        score=original["scores"][model], matches=original["matches"]
                    )
                    cases[f"{model}-{method}-{key}"] = case
                bottleneck = explainers["cbm"][0]
                terms = bottleneck.attributions(image)
                grouped = spatial_evidence(
                    [5, 2, 3, 4],
                    torch.cat((terms[:2].sum(0, keepdim=True), terms[2:])),
                    torch.cat((masks[:2].sum(0, keepdim=True), masks[2:])),
                    additive_reference(bottleneck),
                )
                grouped.update(
                    score=original["scores"][model], matches=original["matches"]
                )
                cases[f"{model}-grouped-{key}"] = grouped
    return dict(
        refs=refs,
        cases=cases,
        checks=checks,
        labels=labels,
        swaps=swaps,
        images={k: rows[0]["image"] for k, rows in checks.items()},
    )
