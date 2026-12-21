"""A small, self-contained selection of examples with their actual agent calls."""

import json
from base64 import b64encode, b64decode
from io import BytesIO
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "examples/web"


def read(name):
    return json.loads((WEB / f"{name}.json").read_text())


def recorded(item):
    source = item["source"]
    trace = item["traces"][-1]
    values = source["groups"]["Attribution"]
    terms = [
        dict(
            name=source["names"][i].replace("Block ", "Concept "),
            value=values[i]["value"],
        )
        for i in trace["focus"]["concepts"]
    ]
    reference = source.get("reference", 0)
    return dict(
        terms=terms,
        reference=reference,
        recovered=sum(t["value"] for t in terms) + reference,
        trace=dict(readers=trace["stages"], writer=trace["synthesis"][0]),
    )


def presentation_data():
    from build_explorer import unpack, image_data
    from cxai_demos.datasets import vehicles
    from cxai_demos.index import VARIANTS
    from cxai_demos.review import target_choices, run_pair

    drawings = {}
    replays = {
        m: read("recordings" if m == "ice" else "recordings-mcd")
        for m in ("ice", "mcd")
    }
    variant = next(v for v in VARIANTS if v.id == "mcd")
    for key, x in vehicles.dataset().items():
        scores = {}
        for label, case, picture in target_choices(variant, key):
            _, _, rows = run_pair(case, picture)
            scores[label] = float(rows[0]["f"])
        winner = max(scores, key=scores.get)
        drawings[key] = dict(
            image=image_data(x),
            scores=scores,
            answer=winner,
            label="Motorcycle"
            if vehicles.DRAWINGS[key].get("motorcycle")
            else "Bicycle",
            **{
                name: recorded(runs[f"{key}/{winner}/provided"])
                for name, runs in replays.items()
            },
        )

    scenes = read("triangles")
    old = read("recordings-triangles")
    highlights = read("recordings-highlights")
    representatives = read("representatives")
    examples = {}
    for key, route in (("t185", "attribution"), ("t70", "presence")):
        inputs = {}
        for m in ("ice", "mcd"):
            sample = unpack(scenes["cases"][m]["samples"][key])
            target, (_, row) = next(iter(sample["targets"].items()))
            archive = old if route == "attribution" else highlights
            entry = recorded(archive[m][f"{key}/{target}/{route}"])
            if abs(row["recovered"] - entry["recovered"]) > 1e-5:
                raise ValueError(f"Stale {key} {m} explanation")
            names = (
                scenes["cases"][m]["names"]["attribution"][target]
                if route == "attribution"
                else representatives[m]
            )
            entry["panels"] = [names[r["concept"]] for r in entry["trace"]["readers"]]
            inputs[m] = entry
        examples[key] = dict(
            image=sample["image"],
            answer=row["f"],
            count=sample["count"],
            route=route,
            **inputs,
        )
    stats = scenes["stats"]
    return dict(
        sums=read("sums"),
        pairs=read("pairs"),
        nsfr=read("nsfr"),
        vehicles=drawings,
        triangles=examples,
        cnn=dict(correct=stats["correct"], total=stats["test"]),
    )


def crop_row(panel):
    """The first localized reference in the three-row contact sheet."""
    from PIL import Image

    image = Image.open(BytesIO(b64decode(panel.split(",", 1)[1])))
    out = BytesIO()
    image.crop((0, 0, image.width, image.height // 3)).save(out, "PNG")
    return "data:image/png;base64," + b64encode(out.getvalue()).decode()


def highlight(image, mask):
    """Show the actual input tiles in the support of a relevance mask."""
    from PIL import Image

    original = Image.open(BytesIO(b64decode(image.split(",", 1)[1]))).convert("RGB")
    visible = Image.new("L", (2, 2))
    visible.putdata([255 if v else 26 for row in mask for v in row])
    out = BytesIO()
    Image.composite(
        original,
        Image.new("RGB", original.size, "white"),
        visible.resize(original.size, Image.Resampling.NEAREST),
    ).save(out, "PNG")
    return "data:image/png;base64," + b64encode(out.getvalue()).decode()


def talk_slides(data):
    """Reuse the actual test inputs, decompositions and recorded language outputs."""
    assets = WEB / "talk"
    slides = (assets / "slides.html").read_text()
    pairs = data["pairs"]
    biased, balanced = (pairs["models"][key] for key in ("biased", "balanced"))
    sample = biased["samples"]["blue-purple"]
    ice = sample["ice"]
    other = balanced["samples"]["blue-purple"]
    writer = ice["trace"]["writer"]
    if (
        writer != other["ice"]["trace"]["writer"]
        or not sample["answer"] < 0 < other["answer"]
    ):
        raise ValueError(
            "The paired writer comparison no longer holds for these recordings."
        )
    agents = read("talk/agents")
    for key, case in agents["cases"].items():
        model, method, color = key.split("-")
        recorded = pairs["models"][model]["samples"]["blue-" + color][method]
        if abs(case["full"]["total"] - recorded["recovered"]) > 1e-5:
            raise ValueError(f"{key} has different evidence in the two presentations")
    pair = agents["cases"]["biased-ice-purple"]["terms"][0]
    ref = agents["refs"][pair["key"]]

    def image(name):
        path = assets / ("llexicorp-" + name)
        mime = "image/jpeg" if path.suffix == ".jpg" else "image/png"
        return f"data:{mime};base64," + b64encode(path.read_bytes()).decode()

    def term(method, name):
        value = next(t["value"] for t in method["terms"] if t["name"] == name)
        return signed(value)

    def signed(value):
        return f"{value:+.3f}".replace("-", "−")

    values = dict(
        lizard=image("lizard.jpg"),
        heatmaps=image("heatmaps.png"),
        eye=image("heatmap-concept5.png"),
        references=image("representatives-concept5.png"),
        orange=pairs["images"]["blue-orange"]["image"],
        purple=pairs["images"]["blue-purple"]["image"],
        **{f"axis{i}": crop_row(p) for i, p in enumerate(agents["panels"])},
        namesPanel=ref["image"],
        namesLabel=ref["raw"],
        mask=highlight(pairs["images"]["blue-purple"]["image"], pair["mask"]),
        purpleScore=term(sample["cbm"], "Purple diamond"),
        badScore=signed(sample["answer"]),
        currentReply=agents["cases"]["biased-ice-purple"]["full"]["writer"]["raw"],
        biasedFlips=biased["stats"]["flips"],
        balancedFlips=balanced["stats"]["flips"],
        icePair=term(ice, "Two blue triangles"),
        iceWords=writer["raw"],
        otherPair=term(other["ice"], "Two blue triangles"),
        sharedInput=writer["inputs"][0],
    )
    for key, value in values.items():
        slides = slides.replace("{{" + key + "}}", escape(str(value)))
    slides = slides.replace("{{css}}", (assets / "slides.css").read_text())
    slides = slides.replace("{{js}}", (assets / "slides.js").read_text())
    return slides.replace("{{examples}}", embedded({"pairs": pairs, "agents": agents}))


def embedded(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")


def render_presentation(data):
    page = (WEB / "presentation.html").read_text()
    page = page.replace(
        "</head>",
        "<!--\n" + (ROOT / "docs/NSFR-LICENSE.txt").read_text() + "-->\n</head>",
    )
    for file in ("presentation.css", "nsfr.js", "presentation.js"):
        page = page.replace("{{" + file + "}}", (WEB / file).read_text())
    return page.replace("{{examples}}", embedded(data))


def write_presentation():
    data = presentation_data()
    out = ROOT / "build/legacy"
    out.mkdir(parents=True, exist_ok=True)
    (out / "presentation.html").write_text(render_presentation(data))
    (out / "talk.html").write_text(talk_slides(data))


if __name__ == "__main__":
    write_presentation()
