"""Build the meeting slides and interactive demo. All recordings work offline."""

import subprocess
from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory

from presentation import ROOT, WEB, embedded, presentation_data, read

HERE = WEB / "meeting"


def text_samples():
    from build_explorer import inventory, sample_data
    from cxai_demos.datasets import text
    from cxai_demos.index import VARIANTS
    from cxai_demos.models.text import sequence_model
    from cxai_demos.word_choice import direction_sample, paired_evidence

    recordings = read("recordings-words")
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
            blocks = paired_evidence(sample, tokens)
            record = recordings[f"{method}/{key}"]
            if blocks != record["blocks"]:
                raise ValueError(f"Stale text evidence for {key} {method}")
            case[method] = record
        cases[key] = case
    return cases


def demo_data():
    from meeting_pairs import meeting_pairs
    from vehicle_demo import build_vehicles, vehicle_methods

    data = presentation_data()
    pairs = meeting_pairs()
    pairs["stats"] = {
        key: dict(model["stats"], layouts=model["stats"]["total"] // 2)
        for key, model in data["pairs"]["models"].items()
    }
    return dict(
        pairs=pairs,
        words=text_samples(),
        digits=data["sums"],
        vehicles=build_vehicles(data["vehicles"]),
        vehicleMethods=vehicle_methods(),
    )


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
    for name in ("demo.css", "demo.js"):
        html = html.replace("{{" + name + "}}", (HERE / name).read_text())
    html = html.replace("{{data}}", embedded(data))
    (ROOT / "docs/demo.html").write_text(html.replace("{{slides}}", "[]"))
    (ROOT / "docs/meeting.html").write_text(
        html.replace("{{slides}}", embedded(slides()))
    )


if __name__ == "__main__":
    build()
