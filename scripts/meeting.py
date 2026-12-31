"""Build the standalone framework guide and interactive demo."""

import base64
import json
import subprocess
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
    from meeting_realizations import original_report

    cases = {}
    for key in ("into", "from", "water"):
        tokens = text.dataset()[key]
        scores = []
        for name in text.TARGETS:
            model = sequence_model(name)
            scores.append(float(model.g(model.h(tokens))))
        case = dict(tokens=list(tokens), scores=scores)
        for method in ("axbench", "direction", "cbllm-gen"):
            sample = (
                direction_sample(tokens, inventory)
                if method == "direction"
                else sample_data(next(c for c in VARIANTS if c.id == method), tokens)
            )
            case[method] = dict(
                blocks=paired_evidence(sample, tokens),
                original=[
                    original_report(sample["targets"][name][0]) for name in text.TARGETS
                ],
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
    from cxai_demos.digit_sums import fit, methods
    from cxai_demos.report import explain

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
    """Save the visual naming calls. Default reading and writing are deterministic."""
    from cxai_demos.language_agent import VisualNamer

    refs = examples()["pairs"]["refs"]
    vision = VisualNamer(model, projector)
    try:
        for ref in refs.values():
            ref["raw"] = vision([ref["image"], ref["contrast"]], prompt=ref["question"])
    finally:
        vision.model.close()
    RECORDING.write_text(
        json.dumps(
            dict(model=Path(model).name, refs=refs), indent=2, ensure_ascii=False
        )
        + "\n"
    )


def demo_data():
    """Recreate each trace from the recorded raw replies, checking every input."""
    from meeting_agent import description, run_all

    data = examples()
    archive = json.loads(RECORDING.read_text())
    refs = archive["refs"]
    for k, ref in data["pairs"]["refs"].items():
        if refs[k] != dict(ref, raw=refs[k]["raw"]):
            raise ValueError(f"Stale naming evidence for concept {k}")
    data["pairs"]["refs"] = refs
    data["pairs"]["pairNames"] = {
        key: description(ref["raw"]) for key, ref in refs.items()
    }
    data["agent"] = archive["model"]
    run_all(data)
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
        (ROOT / "docs/meeting.pdf").write_bytes(pdf.read_bytes())


def render(data, readings, blind, context=None, located=None):
    from meeting_agent import add_selection_data

    add_selection_data(data, located or {})
    html = (HERE / "demo.html").read_text()
    for name in ("demo.css", "prose.js", "gallery.js", "live.js", "tour.js", "demo.js"):
        html = html.replace("{{" + name + "}}", (HERE / name).read_text())
    # Official wordmark from https://cdn.muni.cz/media/4174975/rationai-color.png
    logo = base64.b64encode((HERE / "rationai-color.png").read_bytes()).decode("ascii")
    html = html.replace("{{rationai-logo}}", "data:image/png;base64," + logo)
    # The presentation travels with the standalone demo, including offline.
    from io import BytesIO

    from PIL import Image

    for key, path, width in (
        ("lizard", WEB / "talk/llexicorp-lizard.jpg", 500),
        ("references", HERE / "llexicorp-representatives.png", 440),
        ("fifth", WEB / "talk/llexicorp-representatives-concept5.png", 1200),
        ("heatmaps", WEB / "talk/llexicorp-heatmaps.png", 1210),
        ("eye", WEB / "talk/llexicorp-heatmap-concept5.png", 242),
    ):
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((width, image.height), Image.Resampling.LANCZOS)
            buffer = BytesIO()
            image.save(buffer, "WEBP", quality=92, lossless=key in {"heatmaps", "eye"})
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        html = html.replace("{{" + key + "}}", "data:image/webp;base64," + encoded)
    gallery = HERE / "gallery.json"
    html = html.replace("{{gallery}}", embedded(json.loads(gallery.read_text())))
    html = html.replace("{{observed}}", embedded(readings))
    html = html.replace("{{located}}", embedded(located or {}))
    html = html.replace("{{context}}", embedded(context or {}))
    html = html.replace("{{blind}}", embedded(blind))
    html = html.replace("{{data}}", embedded(data))
    return html


def publish(data):
    from meeting_recordings import replay

    readings = replay(data, HERE / "observations.json")
    blind = replay(data, HERE / "observations.json", agent="blind")
    located = replay(data, HERE / "observations.json", agent="located")
    context = replay(data, HERE / "observations.json", agent="context")
    (ROOT / "docs/index.html").write_text(
        render(data, readings, blind, context, located), encoding="utf-8"
    )


def build():
    publish(demo_data())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", nargs=2, metavar=("MODEL", "PROJECTOR"))
    parser.add_argument(
        "--slides", action="store_true", help="Also rebuild the separate PDF slides"
    )
    args = parser.parse_args()
    if args.slides:
        slides()
    if args.record:
        record(*args.record)
    build()
