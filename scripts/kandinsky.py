"""Train two shape detectors, evaluate a concept method and optionally record visual names."""

import argparse
import json
from functools import lru_cache

import torch
from build_explorer import example_file, inventory, pack
from cxai_demos.kandinsky import COLORS, SHAPES, fit, scenes
from cxai_demos.language_agent import VisualNamer
from cxai_demos.report import explain
from cxai_demos.shape_concepts import REGION_METHODS, method_input
from cxai_demos.visual_naming import image_data, shape_name
from name_concepts import name_group
from threadpoolctl import threadpool_limits

from cxai.agents.verbalization import additive_reference
from cxai.methods import MCD
from cxai.methods.ace import ACE
from cxai.methods.craft import CRAFT


def visual_names(models, paths):
    reference = scenes(12, 18)
    inputs = {f"ref{i+1}": x for i, x in enumerate(reference.images)}
    images = {k: x.movedim(0, -1) for k, x in inputs.items()}
    vision = VisualNamer(*paths)

    @lru_cache(maxsize=None)
    def generate(sheet):
        result = vision([sheet], prompt=vision.shapes)
        print("Name", repr(result), flush=True)
        return result

    try:
        names = name_group(
            {
                k: method_input(next(iter(models.values()))[1], x)
                for k, x in inputs.items()
            },
            images,
            {t: m[1] for t, m in models.items()},
            generate,
            context=False,
        )
        if isinstance(next(iter(models.values()))[1], (ACE, CRAFT)):
            for blocks in [names["presence"], *names["attribution"].values()]:
                for block in blocks:
                    if block["panel"]:
                        block["strip_answer"] = block["label"]
                        block["label"] = shape_name(block["label"])
        return names
    finally:
        vision.model.close()


@torch.no_grad()
def evaluate(net, models):
    test = scenes(32, 20)
    logits = net(test.images)
    samples = {}
    metrics = {}
    for j, (target, (original, method)) in enumerate(models.items()):
        results = []
        for i, x in enumerate(test.images):
            view = method_input(method, x)
            if i >= 4:
                w = method.representations(view)
                terms = method.phi(w)
                results.append([method.g(method.D(w)), method.rho(terms), *terms])
                torch.testing.assert_close(
                    method.predict(view), logits[i, j], atol=2e-5, rtol=1e-5
                )
                continue
            report = explain(method, view)
            torch.testing.assert_close(report["f"], logits[i, j], atol=2e-5, rtol=1e-5)
            results.append([report["f_A"], report["recovered"], *report["phi"]])
            sample = samples.setdefault(
                f"k{i+1}",
                dict(
                    image=image_data(x.movedim(0, -1)),
                    objects=[
                        f"{col} {SHAPES[s]}"
                        for col, s in zip(COLORS, test.shapes[i], strict=True)
                    ],
                    concepts=[f"Block {n+1}" for n in range(original.k)],
                    components=inventory(original, method),
                    targets={},
                ),
            )
            if isinstance(original, MCD):
                sample["concepts"][-1] = "Residual"
            rows = []
            for owner, row in ((original, explain(original, view)), (method, report)):
                row.pop("z")
                row.pop("reconstructed", None)
                rows.append(
                    dict(
                        row,
                        undefined=row.undefined_maps,
                        bias=additive_reference(owner),
                    )
                )
            sample["targets"][target] = rows
        scores = torch.tensor(results)
        positive = test.labels[:, j].bool()
        metrics[target] = dict(
            test=len(scores),
            correct=int(((logits[:, j] > 0) == positive).sum()),
            induced_correct=int(((scores[:, 0] > 0) == positive).sum()),
            fidelity_rmse=float((scores[:, 0] - logits[:, j]).square().mean().sqrt()),
            max_recovery_error=float((scores[:, 1] - scores[:, 0]).abs().max()),
            mean_attribution_present=scores[positive, 2:].mean(0).tolist(),
            mean_attribution_absent=scores[~positive, 2:].mean(0).tolist(),
        )
    return metrics, samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=("ice", "mcd", *REGION_METHODS), default="ice"
    )
    parser.add_argument(
        "--vision",
        nargs=2,
        metavar=("MODEL", "PROJECTOR"),
        help="Regenerate explorer data with a local vision model",
    )
    args = parser.parse_args()
    with threadpool_limits(2):
        net, models = fit(method=args.method)
        metrics, samples = evaluate(net, models)
        print(json.dumps(metrics, indent=2), flush=True)
        if args.vision:
            names = visual_names(models, args.vision)
            output = dict(
                metrics=metrics,
                names=names,
                prompt=VisualNamer.shapes,
                samples={k: pack(v) for k, v in samples.items()},
            )
            example_file("kandinsky", args.method).write_text(
                json.dumps(output, indent=2, ensure_ascii=False) + "\n"
            )
