"""Record explanations on released NSFR images using the authors' pretrained model."""

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import torch
from cxai_demos.language_agent import LocalAgent
from cxai_demos.object_evidence import analyze, minimal_groups, object_method
from cxai_demos.visual_naming import image_data
from nsfr_detector import load_detector, objects
from torch import nn


class Extract(nn.Module):
    d = 11

    def __init__(self, detector, limit):
        super().__init__()
        self.net = detector
        self.e = limit

    def forward(self, images):
        return torch.stack([objects(raw, self.e) for raw in self.net(images)])


def load_reasoner(detector, task):
    from facts_converter import FactsConverter
    from logic_utils import build_infer_module, get_lang
    from nsfr import NSFReasoner
    from valuation import YOLOValuationModule

    lang, clauses, bk, atoms = get_lang(
        "src/lark/exp.lark", "data/lang/", "kandinsky", task
    )
    pm = Extract(detector, len(lang.get_by_dtype_name("object")))
    device = torch.device("cpu")
    vm = YOLOValuationModule(lang, device, task)
    fc = FactsConverter(lang, pm, vm, device)
    im = build_infer_module(clauses, atoms, lang, device, m=len(clauses), infer_step=4)
    return NSFReasoner(pm, fc, im, atoms, bk, clauses)


def imread(path):
    pixels = cv2.resize(cv2.imread(str(path)), (128, 128))
    return torch.from_numpy(pixels).permute(2, 0, 1).flip(0).float() / 255


WEB = Path(__file__).resolve().parents[1] / "examples/web"
TASKS = {
    "red-triangle": ["true/000002", "true/000000", "false/000007", "false/000000"],
    "twopairs": ["true/000000", "false/000007", "true/000002"],
    "closeby": ["true/000000", "true/000004", "false/000000"],
}
THRESHOLD = 0.33


@torch.no_grad()
def experiment(root):
    # The release resolves grammars, data and weights relative to its root.
    previous = Path.cwd()
    os.chdir(root)
    sys.path.insert(0, str(Path("src").resolve()))
    try:
        return evaluate_tasks()
    finally:
        sys.path.pop(0)
        os.chdir(previous)


def evaluate_tasks():
    detector = load_detector()
    out = {}
    for task, selection in TASKS.items():
        model = load_reasoner(detector, task)
        method = object_method(model)
        paths = sorted(Path("data/kandinsky", task, "test").glob("*/*.png"))
        scores = {}
        for path in paths:
            img = imread(path)
            name = path.parent.name + "/" + path.stem
            scores[name] = model.predict(model(img[None]), "kp").item()
        items = {}
        for name in selection:
            path = Path("data/kandinsky", task, "test", name + ".png")
            z, phi, values = analyze(method, imread(path))
            assert abs(scores[name] - values[-1]) < 1e-5
            parts = []
            for j, (row, value) in enumerate(zip(z, phi, strict=True)):
                color = ["red", "yellow", "blue"][int(row[4:7].argmax())]
                shape = ["square", "circle", "triangle"][int(row[7:10].argmax())]
                assert row[10] > 0.25
                parts.append(
                    dict(
                        id=chr(65 + j),
                        name=color + " " + shape,
                        box=row[:4].tolist(),
                        confidence=float(row[10]),
                        value=float(value),
                    )
                )
            display = cv2.resize(
                cv2.imread(str(path)), (336, 336), interpolation=cv2.INTER_AREA
            )
            items[name] = dict(
                image=image_data(torch.from_numpy(display).flip(-1) / 255),
                parts=parts,
                values=values,
                masks=minimal_groups(values, THRESHOLD),
            )
        n = sum((v > THRESHOLD) == k.startswith("true") for k, v in scores.items())
        print(task, n, len(scores), flush=True)
        out[task] = dict(samples=items, correct=n, scores=scores, threshold=THRESHOLD)
    return out


def describe(mask, parts):
    return ", ".join(
        p["id"] + " " + p["name"] for j, p in enumerate(parts) if mask & (1 << j)
    )


def record(item, kind, call):
    groups, parts = item["masks"], item["parts"]
    if kind == "groups":
        if groups:
            inputs = [
                "Sufficient group: "
                + " + ".join(p["name"] for j, p in enumerate(parts) if mask & (1 << j))
                for mask in groups
            ]
            read = "Name the objects in this group in plain English. Preserve their colors and shapes. Omit IDs."
            write = (
                "Each line is a sufficient pair. Reformat as (object and object) OR (object and object). Include every pair. No other text."
                if len(groups) > 1
                else "These objects together are enough. Put this in one sentence, using every object exactly once. No commentary."
            )
        else:
            inputs = [
                "Detected objects: "
                + describe((1 << len(parts)) - 1, parts)
                + ". No subset reached the threshold."
            ]
            read = "Describe the objects and whether any combination sufficed. One short sentence."
            write = "Summarize the result in one plain sentence under 20 words. No speculation."
    else:
        # Keep the presentation short. Include all ties up to a 0.001 score tolerance.
        ranked = sorted(parts, key=lambda p: -abs(p["value"]))
        inputs = [
            f"{p['name']} contributes {p['value']:+.3f}."
            for p in ranked
            if abs(p["value"]) >= abs(ranked[1]["value"]) - 0.001
        ]
        read = "Name this object with its color, shape and signed contribution. One short phrase."
        write = "Describe the leading contributions in one short sentence. Keep the colors and shapes. Do not invent a decision."
    readers = [
        dict(inputs=[cue], question=read, raw=call(read, (cue,))) for cue in inputs
    ]
    observed = tuple(r["raw"] for r in readers)
    writer = dict(inputs=list(observed), question=write, raw=call(write, observed))
    return dict(readers=readers, writer=writer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nsfr", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    model_path = args.model.resolve()
    data = experiment(args.nsfr.resolve())
    agent = LocalAgent(model_path)
    call = lru_cache(None)(agent)
    try:
        for task, run in data.items():
            for case, item in run["samples"].items():
                for kind in ("groups", "shapley"):
                    item[kind] = dict(trace=record(item, kind, call))
                    print(
                        task,
                        case,
                        kind,
                        item[kind]["trace"]["writer"]["raw"],
                        flush=True,
                    )
        (WEB / "nsfr.json").write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
    finally:
        agent.model.close()
