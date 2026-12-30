"""Kandinsky inputs for the meeting. Every layout has a paired diamond swap."""

import torch
from cxai_demos.kandinsky_pairs import (
    PALETTE,
    TILE,
    fit,
    localizations,
    predict_parts,
    scenes,
    tiles,
)
from cxai_demos.spatial_agent import CORNERS, spatial_evidence
from cxai_demos.visual_naming import image_data

from cxai.agents import Reference, contrast
from cxai.agents.verbalization import additive_reference
from cxai.components import NMF, Layer
from cxai.components.spatial import GAP
from cxai.methods import ICE

# One prompt for every unnamed visual concept. Named concepts keep their labels.
NAME = "The first image shows the detected shapes from three positive examples (presence 1). The second image shows negative examples (presence 0) for contrast. Look only at the FIRST image. What shape repeats there? Answer with only its colors followed by its singular shape name. For example, green square or pink and green square. Omit counts."


def naming_evidence(images, maps):
    """The model sees the three highest and lowest scoring examples together."""
    refs = [
        Reference(i, float(mask.max()), image, mask)
        for i, (image, mask) in enumerate(zip(images, maps, strict=True))
    ]

    def render(high, low):
        rows = []
        for group in (high, low):
            blocks = []
            for ref in group:
                patch = ref.signal
                if ref.score:
                    crops = tiles(patch[None]).reshape(4, 3, 24, 24)[
                        ref.localization.flatten().bool()
                    ]
                    patch = torch.cat(list(crops), dim=2).permute(1, 2, 0)
                pad = torch.ones(52, 52, 3)
                offset = (52 - patch.shape[1]) // 2
                y = (52 - patch.shape[0]) // 2
                pad[y : y + patch.shape[0], offset : offset + patch.shape[1]] = patch
                blocks.append(pad)
            rows.append(torch.cat(blocks, 1))
        return [
            image_data(row.repeat_interleave(3, 0).repeat_interleave(3, 1))
            for row in rows
        ]

    # Render once, then record or replay that exact prompt with the visual model.
    high, low = contrast(refs, 3)
    group = high + low
    image, low_image = render(high, low)
    return dict(
        image=image,
        contrast=low_image,
        question=NAME,
        indices=[r.index for r in group],
        presence=[r.score for r in group],
        masks=[r.localization.tolist() for r in group],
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


def ice_reference(train):
    """Use 256 matching and 64 mixed training scenes, 75% orange in each group."""
    groups = []
    for matches, count in ((True, 256), (False, 64)):
        # Select different layouts for every scene. Paired renders differ only
        # in diamond color, so take the purple render of every fourth layout.
        layouts = (train.matches[::2] == matches).nonzero().flatten()[:count]
        purple = torch.arange(count) % 4 == 3
        groups.append(2 * layouts + purple.long())
    return train.images[torch.cat(groups)]


def ice_dictionaries(features):
    """Solve both NMF fits on the same one-hot feature rows.

    The Gram matrix is diagonal with the counts on the diagonal. Keeping the
    k most frequent axes attains the best rank-k squared error with nonnegative
    factors. Return axes in channel order for consistent masks and names.
    """
    counts = features.sum((0, 1))
    order = counts.argsort(descending=True, stable=True)
    return {k: order[:k].sort().values for k in (5, 3)}


def explanation(axes, values, support, representations, bias):
    """Keep the full selected dictionary separate from the nonzero reader inputs."""
    case = spatial_evidence(axes, values, support, bias)
    activation = representations.mean((0, 1))
    relevance = {t["key"]: t["mask"] for t in case["terms"]}
    # This demo distributes each contribution over its detected tiles, just
    # like the relevance shares in spatial_evidence. A pair counts once.
    count = support.sum((1, 2), keepdim=True).clamp_min(1)
    signed = support.double() / count * values.double()[:, None, None]
    case["concepts"] = [
        dict(
            key=str(axis),
            representation=representations[0, :, i].tolist(),
            activation=float(activation[i]),
            value=float(values[i]),
            relevance=relevance.get(str(axis), [[0.0, 0.0], [0.0, 0.0]]),
            support=support[i].tolist(),
            attribution=signed[i].tolist(),
        )
        for i, axis in enumerate(axes)
    ]
    return case


@torch.no_grad()
def assemble(net, heads, train):
    test = scenes(256, 20)
    features = predict_parts(net, ice_reference(train))
    dictionaries = ice_dictionaries(features)

    def cells(x):
        return predict_parts(net, x[None]).reshape(1, 2, 5)

    # The classifier sums the pair and diamond features. GAP averages two cells.
    models = {
        model: {
            k: ICE(
                Layer(cells), GAP(2 * weight, 0.0), dictionary=NMF(torch.eye(5)[axes])
            )
            for k, axes in dictionaries.items()
        }
        for model, weight in heads.items()
    }
    support = localizations(net, train.images)
    refs = {str(i): naming_evidence(train.images, support[:, i]) for i in range(5)}
    # The two matching-pair detectors are mutually exclusive. Group their
    # attributions and their spatial support before selecting naming examples.
    refs["5"] = naming_evidence(train.images, support[:, :2].sum(1))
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
                for k, obj in explainers.items():
                    axes = dictionaries[k]
                    case = explanation(
                        axes.tolist(),
                        obj.attributions(image),
                        masks[axes],
                        obj.representations(image),
                        additive_reference(obj),
                    )
                    case.update(
                        reconstructed=obj.reconstruct(image).tolist(),
                        f_A=float(obj.induced_predict(image)),
                        score=original["scores"][model],
                        matches=original["matches"],
                    )
                    cases[f"{model}-ice{k}-{key}"] = case
                # A naming intervention on the full fit, not a rank-four fit.
                full = explainers[5]
                terms = full.attributions(image)
                coefficients = full.representations(image)
                grouped = explanation(
                    [5, 2, 3, 4],
                    torch.cat((terms[:2].sum(0, keepdim=True), terms[2:])),
                    torch.cat((masks[:2].sum(0, keepdim=True), masks[2:])),
                    torch.cat(
                        (
                            coefficients[..., :2].sum(-1, keepdim=True),
                            coefficients[..., 2:],
                        ),
                        dim=-1,
                    ),
                    additive_reference(full),
                )
                grouped.update(
                    # Grouping changes the report after reconstruction.
                    reconstructed=full.reconstruct(image).tolist(),
                    f_A=float(full.induced_predict(image)),
                    score=original["scores"][model],
                    matches=original["matches"],
                )
                cases[f"{model}-ice5grouped-{key}"] = grouped
    return dict(
        fit=dict(
            samples=len(features),
            counts=features.sum((0, 1)).int().tolist(),
            axes={str(k): axes.tolist() for k, axes in dictionaries.items()},
        ),
        refs=refs,
        cases=cases,
        checks=checks,
        labels=labels,
        swaps=swaps,
        images={k: rows[0]["image"] for k, rows in checks.items()},
    )
