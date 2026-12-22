"""Optional live providers for the single-page explorer."""

import base64
from functools import partial

from cxai.agents import explain_localized, observe_where
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from meeting_birds import records
from cxai.agents import (
    Rule,
    peak_location,
    read,
    observe_and_describe,
    observe_and_read,
    write,
)


def explain(result, agent, calls):
    """Only the observer sees the signal. Neither the reader nor writer sees logits."""
    names = result.get("naming", result)["names"]
    text = "tokens" in result
    x = result["tokens"] if text else result["image"]
    if agent == "located":
        return dict(
            agent=agent,
            **explain_localized(
                Rule(("Score",), result["baseline"]),
                (result["score"],),
                names,
                result["c"],
                result["r"],
                [(v,) for v in result["terms"]],
                lambda i: (x, result["relevance"][i]),
                partial(
                    observe_where,
                    vision=calls.vision,
                    language=calls.language,
                    encoding="mass",
                    subwords=text,
                ),
            ),
        )
    centered = not text and "method" not in result
    selected = sorted(
        range(len(result["terms"])), key=lambda i: -abs(result["terms"][i])
    )[:3]
    readers = []
    for i in selected:
        if result["terms"][i] == 0:
            continue
        name, presence = names[i], result["c"][i]
        field = np.asarray(result["relevance"][i])
        if agent == "peaks":
            peaks = peak_location(field, tokens=x if text else None)
            reader = read(name, presence, peaks, centered=centered)
        else:
            kwargs = dict(
                vision=calls.vision, language=calls.language, centered=centered
            )
            if agent in ("blind", "context"):
                reader = observe_and_describe(
                    name,
                    presence,
                    x,
                    field,
                    context=agent == "context",
                    **kwargs,
                )
            else:
                reader = observe_and_read(
                    name,
                    presence,
                    result["r"][i],
                    x,
                    result["maps"][i],
                    field,
                    **kwargs,
                )
        readers.append(dict(reader, index=i))
    descriptions = {
        p["index"]: (p["description"], (result["terms"][p["index"]],)) for p in readers
    }
    return dict(
        agent=agent,
        readers=readers,
        writer=write(Rule(("Score",), result["baseline"]), descriptions),
    )


class Demo:
    def __init__(self, root):
        self.root = Path(root)
        self.catalogue = {}
        self.samples = {}
        self.labels = {}
        r = self.root
        if not r.is_dir():
            raise ValueError(f"No checkpoint directory at {root}")
        for key, title, count, net in [
            ("imagenet", "ImageNet", 1000, "ResNet-50"),
            ("places365", "Places365", 365, "ResNet-50"),
            ("cifar10", "CIFAR-10", 10, "CLIP RN50"),
            ("cifar100", "CIFAR-100", 100, "CLIP RN50"),
            ("cub", "CUB birds", 200, "ResNet-18"),
        ]:
            if key == "cub":
                folder = r / "cub/CUB_200_2011"
                if not (folder / "images.txt").is_file():
                    continue
                names = records(folder / "classes.txt")
                self.labels[key] = [
                    names[str(i + 1)].split(".", 1)[1].replace("_", " ")
                    for i in range(count)
                ]
                paths = records(folder / "images.txt")
                labels = records(folder / "image_class_labels.txt")
                split = records(folder / "train_test_split.txt")
                picks = {}
                for i, path in paths.items():
                    if split[i] == "0":
                        label = self.labels[key][int(labels[i]) - 1]
                        picks.setdefault(label, (label, folder / "images" / path))
                samples = list(picks.values())
            else:
                if not (r / f"{key}.txt").is_file():
                    continue
                self.labels[key] = (r / f"{key}.txt").read_text().splitlines()
                small = key.startswith("cifar")
                folder = r / (key if small else "photos")
                samples = [
                    (p.stem.split("-" if small else "_", 1)[1].replace("_", " "), p)
                    for p in sorted(folder.glob("*.png" if small else "*.jpg"))
                ]
                if not small:
                    samples.sort(key=lambda pair: pair[0] != "zebra")
            models = {
                m: net + " · " + label
                for m, label in [
                    ("lf_cbm", "LF-CBM"),
                    ("sparse_ft", "sparse classifier"),
                    ("ft", "linear classifier"),
                ]
                if (r / "saved_models" / f"{key}_{m}" / "W_g.pt").is_file()
            }
            methods = {"terms": "Feature contributions"}
            if key == "imagenet" and (r / "resnet50-0676ba61.pth").is_file():
                from importlib.util import find_spec
                from .discovery import ARCHIVE

                models = {"resnet50": "ResNet-50 · ImageNet", **models}
                if (r / ARCHIVE).is_file():
                    methods.update(ice="ICE", mcd="MCD", craft="CRAFT")
                if find_spec("zennit"):
                    methods["crp"] = "CRP"
            if not (models and samples):
                continue
            self.samples[key] = samples
            kind = {"places365": "scene", "cub": "species"}.get(key, "class")
            self.catalogue[key] = dict(
                live=True,
                name=title + " · live",
                question=f"Which {kind} does the model predict?",
                models=models,
                methods=methods,
                defaultMethod="ice" if "ice" in methods else "terms",
                count=count,
                inputs=[str(i) for i in range(len(samples))],
                labels=[s[0].capitalize() for s in samples],
            )
            if key == "imagenet":
                self.catalogue[key]["targets"] = self.labels[key]
        if (r / "prefixes.json").is_file():
            self.samples["language"] = json.loads((r / "prefixes.json").read_text())
            cuts = [
                i for i in range(12, -1, -1) if (r / f"sae-{i}.safetensors").is_file()
            ]
            if cuts:
                self.catalogue["language"] = dict(
                    live=True,
                    name="LAMBADA · live",
                    question="What token does GPT-2 predict next?",
                    defaultMethod=str(cuts[0]),
                    models={"gpt2": "GPT-2 Small"},
                    methods={
                        str(i): "Residual SAE · "
                        + ("output" if i == 12 else f"before block {i+1}")
                        for i in cuts
                    },
                    inputs=[str(i) for i in range(len(self.samples["language"]))],
                    labels=[
                        f"{i+1}. …{s[0][-32:]}"
                        for i, s in enumerate(self.samples["language"])
                    ],
                )
        if not self.catalogue:
            raise ValueError("No pretrained samples and weights found")

    def run(self, args, observer=None, vision_models=None):
        if not isinstance(args, dict):
            raise ValueError("Invalid request")
        dataset, model, method, key = args["choice"]
        d = self.catalogue[dataset]
        if (
            model not in d["models"]
            or method not in d["methods"]
            or key not in d["inputs"]
        ):
            raise ValueError("Unknown combination")
        extended = args["version"] == "extended"
        agent = args["agent"]
        if args["version"] not in ("extended", "original") or agent not in (
            "peaks",
            "blind",
            "context",
            "located",
            "observer",
        ):
            raise ValueError("Invalid mode")
        source = args.get("custom")
        target = args.get("target")
        if target is not None and dataset != "imagenet":
            raise ValueError("Manual target selection requires ImageNet")
        if dataset == "language":
            from .language import predict

            text, reference = self.samples[dataset][int(key)]
            if source is not None:
                if not isinstance(source, str) or len(source) > 2000:
                    raise ValueError("Invalid prefix")
                text, reference = source, None
            result = predict(self.root, int(method), text, extended)
            result["reference"] = reference
        else:
            from .vision import classify

            label, path = self.samples[dataset][int(key)]
            if source is not None:
                path = BytesIO(base64.b64decode(source, validate=True))
            with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as img:
                w, h = img.size
                if max(w, h) > 6000 or w * h > 16000000 or max(w, h) > 10 * min(w, h):
                    raise ValueError(
                        "Use an image of up to 16 megapixels with aspect ratio below 10."
                    )
                image = ImageOps.exif_transpose(img).convert("RGB")
            result = classify(
                self.root,
                dataset,
                model,
                image,
                self.labels[dataset],
                extended,
                method,
                target,
            )
            if source is None and dataset != "places365":
                result["reference"] = label
        if extended and observer and agent == "located":
            from .feature_names import assign_features
            from .naming import MODEL

            assign_features(
                self.root,
                (dataset, model, method, key),
                result,
                observer(),
                vision_models[0] if vision_models else MODEL,
            )
        return self.describe(result, extended, agent, observer, vision_models)

    def describe(self, result, extended, agent, observer=None, vision_models=None):
        """Apply the same namer, observer and reporter to live or saved outputs."""
        if result.get("exemplars"):
            from .naming import MODEL, PROJECTOR, assign

            def name(prompt, panel):
                return observer().vision(prompt, panel)

            assign(
                self.root,
                result,
                name if observer else None,
                vision_models or (MODEL, PROJECTOR),
            )
        if extended:
            if agent != "peaks" and not observer:
                raise ValueError("Start the server with --vision to run the observer.")
            result["trace"] = explain(
                result, agent, observer() if agent != "peaks" else None
            )
            if agent in ("located", "peaks"):
                from meeting_agent import selection_data

                names = result.get("naming", result)["names"]

                def inputs(i):
                    peak = peak_location(
                        result["relevance"][i], tokens=result.get("tokens")
                    )
                    return names[i], result["c"][i], peak

                trace = result["trace"]
                if agent == "peaks":
                    from cxai.agents import report

                    trace["relevance"] = result["r"]
                    trace["selected"] = [r["index"] for r in trace["readers"]]
                    trace["reporter"] = report(
                        Rule(("Score",), result["baseline"]),
                        (result["score"],),
                        [(v,) for v in result["terms"]],
                        trace["selected"],
                    )
                result["selectionData"] = selection_data(
                    Rule(("Score",), result["baseline"]),
                    (result["score"],),
                    [(v,) for v in result["terms"]],
                    inputs,
                    trace["selected"],
                    trace["relevance"],
                )
        return result
