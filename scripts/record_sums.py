"""Reproduce the handwritten sums, classifier evaluation and independent local calls."""

import argparse
from functools import lru_cache
import json

import torch

from build_explorer import WEB
from cxai_demos.digit_sums import fit, methods, pair_accuracy
from cxai_demos.language_agent import LocalAgent, summarize_terms
from cxai_demos.visual_naming import image_data

# Illustrations only. Pair accuracy below uses every unordered pair in the test split.
PAIRS = [(1292, 648), (489, 1773), (1079, 966), (1666, 861), (1379, 1438)]
READ = (
    "In one short clause, report which side and digit this concept represents "
    "and how much it adds. No speculation."
)
WRITE = (
    "Which digits are represented on which sides? Use one short plain sentence. "
    "Mention each side only once. Report only the digits given."
)


def display(x):
    # Enlarge only the display copy. The digit readers use unmodified 8x8 inputs.
    paper = torch.ones((12, 24, 3))
    for j, digit in enumerate(x):
        left = 2 + 12 * j
        paper[2:10, left : left + 8] -= digit[0, ..., None] * torch.tensor(
            [0.92, 0.87, 0.76]
        )
    return image_data(paper)


@torch.no_grad()
def build(call):
    with torch.enable_grad():
        x, y, train, test, models = fit()
    result = dict(train=len(train), test=len(test), images={}, models={})
    for a, b in PAIRS:
        assert a in test and b in test and a != b
        result["images"][f"{a}-{b}"] = dict(
            image=display(x[[a, b]]), labels=[int(y[a]), int(y[b])]
        )
    for key, net in models.items():
        pred = net(x[test]).argmax(-1)
        cbm, ice, axes = methods(net, x[train])
        keep = torch.isin(pred, axes)
        stats = pair_accuracy(pred, y[test])
        result["models"][key] = dict(
            stats=stats,
            axes=axes.tolist(),
            retained=pair_accuracy(pred * keep, pred)["correct"],
            samples={},
        )
        for a, b in PAIRS:
            pair = x[[a, b]]
            answer = int(cbm.predict(pair))
            assert int(ice.predict(pair)) == answer
            entry = dict(answer=answer)
            for name, method in [("cbm", cbm), ("ice", ice)]:
                values = method.attributions(pair)
                positions = method.representations(pair)
                if name == "cbm":
                    by_side = values.reshape(2, 10)
                    ids = list(range(10))
                else:
                    by_side = positions.view(2, -1) * axes
                    torch.testing.assert_close(by_side.sum(0), values)
                    ids = axes.tolist()
                recovered = int(method.recover_from_attributions(pair))
                assert recovered == int(by_side.sum())
                terms = [
                    dict(
                        name=f"{('Left','Right')[side]} digit {ids[i]}",
                        value=int(by_side[side, i]),
                    )
                    for side, i in by_side.nonzero().tolist()
                ]
                assert terms
                trace = summarize_terms(terms, call, READ, WRITE)
                print(
                    key,
                    a,
                    b,
                    answer,
                    name,
                    recovered,
                    trace["writer"]["raw"],
                    flush=True,
                )
                entry[name] = dict(terms=terms, recovered=recovered, trace=trace)
            result["models"][key]["samples"][f"{a}-{b}"] = entry
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    torch.set_num_threads(2)
    agent = LocalAgent(parser.parse_args().model)
    try:
        results = build(lru_cache(None)(agent))
        (WEB / "sums.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n"
        )
    finally:
        agent.model.close()
