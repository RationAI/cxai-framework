"""Kandinsky inputs for the meeting. Every layout has a paired diamond swap."""

import argparse
from functools import lru_cache
import json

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
from cxai_demos.language_agent import LocalAgent, VisualNamer
from cxai_demos.spatial_agent import CORNERS, compose_spatial, spatial_evidence
from cxai_demos.visual_naming import image_data
from record_talk import OUT, references, visual_calls

EXTRA = OUT.parents[1] / "meeting" / "patterns.json"
# Index the orange member of each held-out pair. Keep the original blue bookmarks.
LAYOUTS = {"": 2, "red-": 32, "mixed-": 6}
COLORS = ("orange", "purple")
WRITER_CASE = "balanced-cbm-mixed-orange"
VALUES_PROMPT = (
    "Explain these contributions in plain English. Preserve both signed values, "
    "the names and the locations. Write how much each concept raises or lowers "
    "the Yes score. Then give the total and say which answer it favors. Use three sentences."
)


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
    refs = {str(i): references(train.images, support[:, i]) for i in range(5)}
    refs["2"]["question"] = (
        "Name the repeated shape. Answer with only its two colors and "
        "singular shape name in four words. Omit counts."
    )
    cases, checks, labels, swaps = {}, {}, {}, {}
    for prefix, start in LAYOUTS.items():
        for offset, color in enumerate(COLORS):
            key = prefix + color
            idx = start + offset
            image = test.images[idx]
            masks = localizations(net, image[None])[0]
            checks[key] = interventions(test, idx, net, heads)
            original = checks[key][0]
            labels[key] = f"{original['pair']}, {color} diamond"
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
    return dict(
        refs=refs,
        cases=cases,
        checks=checks,
        labels=labels,
        swaps=swaps,
        images={k: rows[0]["image"] for k, rows in checks.items()},
    )


def record(model, projector):
    data = inputs()
    original = json.loads(OUT.read_text())
    refs = {k: v for k, v in data["refs"].items() if k not in original["refs"]}
    vision = VisualNamer(model, projector)
    try:
        visual_calls(vision, refs)
    finally:
        vision.model.close()
    names = {k: v["raw"] for k, v in (original["refs"] | refs).items()}
    agent = LocalAgent(model)
    call = lru_cache(None)(agent)
    traces = {}
    try:
        for key, case in data["cases"].items():
            if key in original["cases"] or not case["terms"]:
                continue
            trace = compose_spatial(case, names, call)
            traces[key] = trace
            print(key, trace["writer"]["raw"], flush=True)
        # Reuse the exact evidence and reader reports, changing only the writer prompt.
        evidence = traces[WRITER_CASE]["writer"]["inputs"]
        alternate_writer = dict(
            question=VALUES_PROMPT,
            inputs=evidence,
            raw=call(VALUES_PROMPT, tuple(evidence)),
        )
    finally:
        agent.model.close()
    EXTRA.write_text(
        json.dumps(
            dict(refs=refs, traces=traces, alternate_writer=alternate_writer),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


def meeting_pairs():
    """Reject stale references and replies if the inputs or the detector change."""
    data = inputs()
    old = json.loads(OUT.read_text())
    extra = json.loads(EXTRA.read_text())
    refs = old["refs"] | extra["refs"]
    for axis, ref in data["refs"].items():
        if refs[axis] != dict(ref, raw=refs[axis]["raw"]):
            raise ValueError(f"Stale reference crops for axis {axis}")
    data["refs"] = refs
    names = {k: v["raw"] for k, v in refs.items()}
    for key, case in data["cases"].items():
        if not case["terms"]:
            continue  # No reader or writer call for a zero-evidence reconstruction.
        if key in old["cases"]:
            saved = old["cases"][key]
            if "first" in saved:
                case["first"] = saved["first"]
            trace = saved["full"]
        else:
            trace = extra["traces"][key]
        replies = iter([*trace["readers"], trace["writer"]])
        replay = compose_spatial(case, names, lambda *_: next(replies)["raw"])
        if replay != trace:
            raise ValueError(f"Stale explanation for {key}")
        case["full"] = trace
    case = data["cases"][WRITER_CASE]
    writer = extra["alternate_writer"]
    if (
        writer["inputs"] != case["full"]["writer"]["inputs"]
        or writer["question"] != VALUES_PROMPT
    ):
        raise ValueError(
            "The writer comparison requires identical evidence and reader reports"
        )
    case["numbers"] = dict(case["full"], writer=writer)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("projector")
    args = parser.parse_args()
    record(args.model, args.projector)
