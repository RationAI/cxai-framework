"""Reproduce the paired Kandinsky shortcut experiment and its explorer examples."""

import argparse
import json
from functools import lru_cache

import torch
from build_explorer import WEB, compact_maps, inventory, pack
from cxai_demos.language_agent import VisualNamer
from cxai_demos.report import explain
from cxai_demos.shape_concepts import method_input
from cxai_demos.triangle_count import TARGET, fit, highlights, outcomes, scenes
from cxai_demos.visual_naming import image_data, photo_observations, shape_name
from name_concepts import name_group
from threadpoolctl import threadpool_limits

from cxai.agents.verbalization import additive_reference
from cxai.methods import MCD
from cxai.methods.crp import CRP

CROP_PROMPT = "Name the most prominent colored shape. Ignore faded shapes. Reply only with a color and shape, or mixed if unclear."


def compare_crops(block, ask):
    """Keep the original strip answer, plus a separate reading of each crop."""
    if block["panel"]:
        block["strip_answer"] = block["label"]
        block["label"] = shape_name(block["strip_answer"])
        block["crop_prompt"] = CROP_PROMPT
        _, block["crop_answers"] = photo_observations(block, ask)


@torch.no_grad()
def evaluate(net, methods, test):
    logits = net(test.images)[:, 0]
    labels = test.labels
    decisions = logits > 0
    stats = dict(
        test=len(logits),
        correct=int((decisions == labels).sum()),
        switches=int((decisions[::2] != decisions[1::2]).sum()),
    )
    results = {}
    for key, (_, method) in methods.items():
        scores = []
        for x, logit in zip(test.images, logits, strict=True):
            view = method_input(method, x)
            torch.testing.assert_close(
                method.predict(view), logit, atol=2e-5, rtol=1e-5
            )
            recovered = method.recover_from_attributions(view)
            torch.testing.assert_close(
                recovered, method.induced_predict(view), atol=2e-5, rtol=1e-5
            )
            scores.append(recovered)
        results[key] = torch.stack(scores)
        stats[key] = dict(
            rmse=float((results[key] - logits).square().mean().sqrt()),
            counts={
                name: int(mask.sum())
                for name, mask in outcomes(logits, results[key], labels).items()
            },
        )
    # Remove just the final term while keeping the fitted projections and bias.
    mcd = methods["mcd"][1]
    residuals = torch.stack([mcd.attributions(x)[-1] for x in test.images])
    subtotal = results["mcd"] - residuals
    stats["mcd"]["withoutResidual"] = dict(
        matches=int(((subtotal > 0) == decisions).sum()),
        rmse=float((subtotal - logits).square().mean().sqrt()),
        changedCorrect=int(((subtotal > 0) != decisions)[decisions == labels].sum()),
    )
    examples = highlights(logits, results["ice"], labels)
    stats["examples"] = {name: f"t{i+1}" for name, i in examples.items()}
    # Keep the two agreement examples shared where possible. Each method
    # supplies its own reversal examples so a zero cell never opens a fake case.
    indices = set(examples.values())
    for method, scores in results.items():
        chosen = highlights(logits, scores, labels)
        for key, mask in outcomes(logits, scores, labels).items():
            if key.endswith("Same") and key in examples and mask[examples[key]]:
                chosen[key] = examples[key]
        stats[method]["examples"] = {key: f"t{i+1}" for key, i in chosen.items()}
        indices.update(chosen.values())
    retained = sorted({j for i in indices for j in (i, i ^ 1)})
    # Pick a real example where omitting the residual and using ICE both
    # reverse a correct decision. Reuse an existing scene for all methods.
    candidates = [
        i
        for i in retained
        if decisions[i] == labels[i]
        and (results["ice"][i] > 0) != decisions[i]
        and (subtotal[i] > 0) != decisions[i]
    ]
    if candidates:
        contrast = max(candidates, key=lambda i: abs(float(logits[i])))
        stats["mcd"]["contrast"] = f"t{contrast + 1}"
    return stats, retained


@torch.no_grad()
def export_samples(pair, test, indices):
    original, extended = pair
    samples = {}
    for i in indices:
        x = test.images[i]
        rows = []
        for method in pair:
            row = explain(method, method_input(method, x))
            row.pop("z")
            row.pop("reconstructed", None)
            rows.append(
                dict(row, undefined=row.undefined_maps, bias=additive_reference(method))
            )
        concepts = [f"Block {n+1}" for n in range(original.k)]
        if isinstance(original, MCD):
            concepts[-1] = "Residual"
        sample = dict(
            image=image_data(x.movedim(0, -1)),
            objects=test.objects(i),
            count=int(test.counts[i]),
            twin=f"t{(i^1)+1}",
            concepts=concepts,
            components=inventory(original, extended),
            targets={TARGET: rows},
        )
        if isinstance(original, CRP):
            compact_maps(sample)
        samples[f"t{i+1}"] = pack(sample)
    return samples


def export(methods, test, stats, indices, paths):
    reference = scenes(24, 53)
    inputs = {f"ref{i+1}": x for i, x in enumerate(reference.images)}
    images = {k: x.movedim(0, -1) for k, x in inputs.items()}
    cases = {
        k: dict(samples=export_samples(pair, test, indices))
        for k, pair in methods.items()
    }
    vision = VisualNamer(*paths)

    @lru_cache(maxsize=None)
    def generate(sheet):
        result = vision([sheet], prompt=vision.shapes)
        print("Name", repr(result), flush=True)
        return result

    @lru_cache(maxsize=None)
    def ask_crop(tile):
        return vision([tile], prompt=CROP_PROMPT)

    try:
        for key, (_, method) in methods.items():
            cases[key]["names"] = name_group(
                {k: method_input(method, x) for k, x in inputs.items()},
                images,
                {TARGET: method},
                generate,
                context=False,
            )
            names = cases[key]["names"]
            for block in names["presence"] + names["attribution"][TARGET]:
                if key == "crp" and block["panel"]:
                    block["strip_answer"] = block["label"]
                    block["label"] = shape_name(block["label"])
                else:
                    compare_crops(block, ask_crop)
    finally:
        vision.model.close()
    (WEB / "triangles.json").write_text(
        json.dumps(
            dict(stats=stats, cases=cases, prompt=vision.shapes),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vision",
        nargs=2,
        metavar=("MODEL", "PROJECTOR"),
        help="Save examples and visual names for the explorer",
    )
    args = parser.parse_args()
    with threadpool_limits(2):
        net, methods = fit()
        test = scenes(128, 54)
        stats, indices = evaluate(net, methods, test)
        print(json.dumps(stats, indent=2), flush=True)
        if args.vision:
            export(methods, test, stats, indices, args.vision)
