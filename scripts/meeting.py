"""Build the meeting slides and interactive demo. All recordings work offline."""

import json
import subprocess
from functools import lru_cache
from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory

from presentation import ROOT, WEB, embedded, read

HERE = WEB / "meeting"


def text_samples():
    from build_explorer import inventory, sample_data
    from cxai_demos.datasets import text
    from cxai_demos.index import VARIANTS
    from cxai_demos.models.text import sequence_model
    from cxai_demos.word_choice import direction_sample, paired_evidence

    cases = {}
    for key in ("into", "from", "water"):
        tokens = text.dataset()[key]
        scores = []
        for name in text.TARGETS:
            model = sequence_model(name)
            scores.append(float(model.g(model.h(tokens))))
        case = dict(tokens=tokens, scores=scores)
        for method in ("axbench", "direction", "cbllm-gen"):
            sample = (
                direction_sample(tokens, inventory)
                if method == "direction"
                else sample_data(next(c for c in VARIANTS if c.id == method), tokens)
            )
            case[method] = dict(
                blocks=paired_evidence(sample, tokens),
                outputs=[
                    {
                        key: row[key].tolist()
                        for key in (
                            "C",
                            "reconstructed",
                            "f_A",
                            "recovered",
                            "phi",
                            "native_relevance",
                            "native_scores",
                            "c",
                            "r",
                            "native_maps",
                            "concept_maps",
                            "attribution_maps",
                            "relevance_maps",
                        )
                        if key in row
                    }
                    for _, row in (sample["targets"][name] for name in text.TARGETS)
                ],
            )
        cases[key] = case
    return cases


def digit_samples():
    """Reconstruct all the concept columns, including zero terms omitted by readers."""
    import torch
    from cxai import explain
    from cxai_demos.digit_sums import fit, methods

    digits = read("sums")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        x, _, train, _, nets = fit()
        with torch.no_grad():
            for model, net in nets.items():
                spec = digits["models"][model]
                cbm, ice, axes = methods(net, x[train])
                if axes.tolist() != spec["axes"]:
                    raise ValueError("Digit dictionary changed")
                for key, sample in spec["samples"].items():
                    pair = x[[int(i) for i in key.split("-")]]
                    for name, method in (("cbm", cbm), ("ice", ice)):
                        item = sample[name]
                        item.pop("trace", None)
                        out = explain(method, pair)
                        if (
                            float(out["f"]) != sample["answer"]
                            or float(out["recovered"]) != item["recovered"]
                        ):
                            raise ValueError("Digit prediction changed")
                        if name == "ice":
                            by_side = out["C"][0] * axes
                            indices = axes.tolist()
                        else:
                            by_side = torch.zeros(2, 20)
                            by_side[0, :10] = out["phi"][:10]
                            by_side[1, 10:] = out["phi"][10:]
                            indices = list(range(10)) * 2
                        torch.testing.assert_close(by_side.sum(0), out["phi"])
                        ids = by_side.nonzero().tolist()
                        for (side, i), term in zip(ids, item["terms"], strict=True):
                            label = ("Left", "Right")[side]
                            if term != dict(
                                name=f"{label} digit {indices[i]}",
                                value=int(by_side[side, i]),
                            ):
                                raise ValueError("Digit attribution changed")
                        item["reader_ids"] = [i for _, i in ids]
                        item["output"] = {
                            k: v.tolist() for k, v in out.items() if k not in ("z", "f")
                        }
                        item["output"]["by_side"] = by_side.tolist()
    finally:
        torch.set_num_threads(threads)
    return digits


def examples():
    from meeting_pairs import inputs
    from vehicle_demo import build_vehicles, vehicle_methods

    pairs = inputs()
    pairs["stats"] = {
        key: dict(model["stats"], layouts=model["stats"]["total"] // 2)
        for key, model in read("pairs")["models"].items()
    }
    # Counterfactual checks belong to the offline evaluation, not the demo.
    pairs.pop("checks")
    pairs.pop("swaps")
    digits = digit_samples()
    return dict(
        pairs=pairs,
        words=text_samples(),
        digits=digits,
        vehicles=build_vehicles(),
        vehicleMethods=vehicle_methods(),
    )


RECORDING = HERE / "agents.json"


def record(model, projector):
    """Record all cases, sharing only calls with identical prompts and evidence."""
    from cxai_demos.language_agent import LocalAgent, VisualNamer
    from cxai.agent import explain
    from meeting_agent import select, selections
    from record_talk import visual_calls

    data = examples()
    refs = data["pairs"]["refs"]
    vision = VisualNamer(model, projector)
    try:
        visual_calls(vision, refs)
    finally:
        vision.model.close()
    agent = LocalAgent(model)
    traces = {}
    call = lru_cache(None)(agent)
    try:
        for choice in selections(data):
            _, src, _ = select(data, choice)
            key = "/".join(choice)
            traces[key] = explain(src, call)
            print(key, flush=True)
    finally:
        agent.model.close()
    write_recording(agent.name, refs, traces)


def write_recording(model, refs, traces):
    RECORDING.write_text(
        json.dumps(
            dict(model=model, refs=refs, traces=traces), indent=2, ensure_ascii=False
        )
        + "\n"
    )


def demo_data():
    """Recreate each trace from the recorded raw replies, checking every input."""
    from cxai.agent import explain
    from meeting_agent import description, select, selections

    data = examples()
    archive = json.loads(RECORDING.read_text())
    refs = archive["refs"]
    for k, ref in data["pairs"]["refs"].items():
        if refs[k] != dict(ref, raw=refs[k]["raw"]):
            raise ValueError(f"Stale naming evidence for concept {k}")
    data["pairs"]["refs"] = refs
    data["pairs"]["pairNames"] = {
        key: description(ref["raw"], 1 if key in ("3", "4") else 2)
        for key, ref in refs.items()
    }
    data["agent"] = archive["model"]
    saved = archive["traces"]
    for choice in selections(data):
        row, source, _ = select(data, choice)
        key = "/".join(choice)
        trace = saved.pop(key)
        if trace is None and not source.concepts:
            continue
        replies = iter([*trace["readers"], trace["writer"]])
        replay = explain(source, lambda *_: next(replies)["raw"])
        if replay != trace:
            raise ValueError(f"Stale agent recording for {key}")
        row["trace"] = trace
    if saved:
        raise ValueError("Unreferenced demo recordings")
    return data


def slides():
    with TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "meeting.pdf"
        for _ in range(2):
            proc = subprocess.run(
                [
                    "pdflatex",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    "-output-directory=" + tmp,
                    "meeting.tex",
                ],
                cwd=HERE,
                stdout=subprocess.PIPE,
                text=True,
            )
            if proc.returncode or "Overfull" in proc.stdout:
                raise RuntimeError(proc.stdout[-2500:])
        count = (
            subprocess.check_output(["pdfinfo", pdf], text=True)
            .split("Pages:")[1]
            .split()[0]
        )
        if int(count) != 10:
            raise ValueError("Check slide and demo navigation")
        images = []
        for i in range(1, int(count) + 1):
            target = Path(tmp) / "page.svg"
            subprocess.run(
                ["pdftocairo", "-svg", "-f", str(i), "-l", str(i), pdf, target],
                check=True,
            )
            images.append(
                "data:image/svg+xml;base64," + b64encode(target.read_bytes()).decode()
            )
        (ROOT / "docs/meeting.pdf").write_bytes(pdf.read_bytes())
        return images


def build():
    data = demo_data()
    html = (HERE / "demo.html").read_text()
    for name in ("demo.css", "prose.js", "demo.js"):
        html = html.replace("{{" + name + "}}", (HERE / name).read_text())
    html = html.replace("{{data}}", embedded(data))
    (ROOT / "docs/demo.html").write_text(html.replace("{{slides}}", "[]"))
    (ROOT / "docs/meeting.html").write_text(
        html.replace("{{slides}}", embedded(slides()))
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", nargs=2, metavar=("MODEL", "PROJECTOR"))
    args = parser.parse_args()
    if args.record:
        record(*args.record)
    build()
