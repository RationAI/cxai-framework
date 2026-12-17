"""Reproduce the matching experiment, score decomposition and reader/writer calls."""

import argparse
from functools import lru_cache
import json

import torch

from build_explorer import WEB
from cxai_demos.kandinsky_pairs import NAMES, fit, methods, predict_parts, scenes
from cxai_demos.language_agent import LocalAgent, summarize_terms
from cxai_demos.visual_naming import image_data

READ = "Say what supports Yes or No in one short clause. Keep the feature name. Omit numbers."
WRITE = (
    "In one short, natural sentence, tell me which features favor Yes or No. "
    "Use only the observations above. No numbers."
)


@torch.no_grad()
def build(call):
    with torch.enable_grad():
        net, heads, train = fit()
    test = scenes(256, 20)
    parts = predict_parts(net, test.images)
    # Choose paired interventions and negative controls before looking at agent calls.
    selected = {
        "blue-orange": 2,
        "blue-purple": 3,
        "mixed-orange": 4,
        "red-orange": 0,
        "red-purple": 1,
    }
    images = {
        k: dict(
            image=image_data(test.images[i]),
            matches=bool(test.matches[i]),
            purple=bool(test.purple[i]),
        )
        for k, i in selected.items()
    }
    models = {}
    for key, weight in heads.items():
        answers = parts.sum(1) @ weight
        correct = (answers > 0) == test.matches
        stats = dict(
            correct=int(correct.sum()),
            total=len(correct),
            flips=int(((answers[::2] > 0) != (answers[1::2] > 0)).sum()),
        )
        print(key, stats, flush=True)
        methods_by_name = methods(
            net, weight, train.images[train.matches & ~train.purple]
        )
        samples = {}
        for name, i in selected.items():
            entry = dict(answer=float(answers[i]))
            for method, (realization, axes) in methods_by_name.items():
                image = test.images[i]
                torch.testing.assert_close(realization.predict(image), answers[i])
                terms = [
                    dict(name=NAMES[int(axis)], value=float(value))
                    for axis, value in zip(
                        axes, realization.attributions(image), strict=True
                    )
                    if abs(value) > 1e-6
                ]
                recovered = float(realization.recover_from_attributions(image))
                assert abs(recovered - sum(t["value"] for t in terms)) < 1e-5
                terms.sort(key=lambda t: -abs(t["value"]))
                trace = summarize_terms(terms, call, READ, WRITE, votes=True)
                print(name, method, trace["writer"]["raw"], flush=True)
                entry[method] = dict(terms=terms, recovered=recovered, trace=trace)
            samples[name] = entry
        models[key] = dict(stats=stats, samples=samples)
    return dict(models=models, images=images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    torch.set_num_threads(2)
    agent = LocalAgent(parser.parse_args().model)
    try:
        results = build(lru_cache(None)(agent))
        (WEB / "pairs.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n"
        )
    finally:
        agent.model.close()
