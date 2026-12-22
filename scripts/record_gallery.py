"""Record held-out examples with the installed checkpoints for static hosting."""

import argparse
import gzip
import json
from pathlib import Path

from pretrained import Demo

# Keep the original URL indices so the same link works on the live server.
PICKS = {
    "imagenet": [0, 5, 2, 7],
    "places365": [0, 5, 2, 7],
    "cifar10": [0, 2, 1, 3],
    "cifar100": [6, 2, 1, 9],
    "cub": [56, 25, 190, 53],
    "language": [0, 1, 5, 6],
}
ROOT = Path("build/pretrained")
STAGING = Path("build/gallery")


def record(demo, choice):
    def run(version):
        return demo.run(dict(choice=choice, version=version, agent="peaks"))

    original = run("original")
    extended = run("extended")
    # Keep both outputs independently verifiable without duplicating large maps.
    shared = [k for k, v in original.items() if k in extended and extended[k] == v]
    if "answer" not in shared or "score" not in shared:
        raise ValueError(f"Different prediction for {choice}")
    return dict(
        choice=choice,
        shared=shared,
        extended=extended,
        original={k: v for k, v in original.items() if k not in shared},
    )


def encode(data):
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    return gzip.compress(raw, compresslevel=3, mtime=0)


def collect():
    STAGING.mkdir(exist_ok=True, parents=True)
    demo = Demo(ROOT)
    for dataset, inputs in PICKS.items():
        spec = demo.catalogue[dataset]
        for method in sorted(spec["methods"], key=lambda m: m != "ice"):
            for index in inputs:
                for model in spec["models"]:
                    choice = [dataset, model, method, str(index)]
                    path = STAGING / ("-".join(choice) + ".gz")
                    if path.exists():
                        continue
                    data = record(demo, choice)
                    o = data["extended"]
                    payload = encode(data)
                    path.write_bytes(payload)
                    print(
                        path.stem,
                        o["answer"],
                        round(o["score"], 3),
                        round(o["recovered"], 3),
                        len(payload),
                    )


NOTES = {
    "imagenet": [
        "Compare how closely ICE and MCD recover the zebra logit.",
        "Switch classifiers and check the size of the ICE recovery gap.",
        "Compare the winning cat class with the reference label.",
        "Compare the cliff with the same photo under Places365.",
    ],
    "places365": [
        "Does the inferred setting change when you switch classifiers?",
        "All three classifiers agree here. Inspect their strongest contributions.",
        "What scene do the classifiers infer from a close-up of a cat?",
        "The three classifiers pick different scenes. Check the top five scores.",
    ],
    "cifar10": [
        "Switch classifiers to see which one confuses this cat with a frog.",
        "On this airplane the two classifiers disagree in the opposite direction.",
        "Both predict a ship. Compare their margins over the runner-up.",
        "Compare the frog with the cat that the sparse classifier calls a frog.",
    ],
    "cifar100": [
        "Both classifiers miss the camel in different ways.",
        "Both predict an otter. Does score recovery tell you whether they are right?",
        "Compare the named concepts with the sparse classifier’s features.",
        "Both predict an apple. Check how close the runner-up comes.",
    ],
    "cub": [
        "Both models recognize this grosbeak. Which parts of the bird stand out?",
        "Switch classifiers to see the cowbird become a crow.",
        "The two classifiers disagree on the woodpecker species.",
        "Both mistake this grosbeak for an Indigo Bunting.",
    ],
    "language": [
        "The predicted token differs from the reference word. Compare the reconstructed logits.",
        "The model predicts the reference word. Does its score survive reconstruction?",
        "Compare the output dictionary with an earlier one on the same prediction.",
        "Check which tokens affect the score and which activations were actually tested.",
    ],
}


def manifest(base):
    demo = Demo(ROOT)
    datasets = {}
    for key, picks in PICKS.items():
        spec = demo.catalogue[key].copy()
        spec.pop("targets", None)
        spec.pop("live")
        if key == "language":
            spec["defaultMethod"] = "7"
        spec.update(
            recorded=True,
            name=spec["name"].removesuffix(" · live") + " · recorded",
            labels=[spec["labels"][i] for i in picks],
            inputs=list(map(str, picks)),
            notes=dict(zip(map(str, picks), NOTES[key], strict=True)),
        )
        datasets[key] = spec
    return dict(base=base, datasets=datasets)


def save_manifest(base):
    path = Path("examples/web/meeting/gallery.json")
    path.write_text(json.dumps(manifest(base), indent=2, ensure_ascii=False) + "\n")


def finish(demo, data, calls):
    """Attach the explanations after inference. Never show a preview as a reply."""
    from pretrained.feature_names import assign_features
    from pretrained.naming import MODEL

    result = data["extended"]
    assign_features(ROOT, data["choice"], result, calls)
    demo.describe(result, True, "located", lambda: calls)
    _, model, method, _ = data["choice"]
    if (model != "lf_cbm" or method != "terms") and "naming" not in result:
        raise ValueError(f"No naming calls for {data['choice']}")
    if "naming" in result and "naming" not in data["shared"]:
        data["shared"].append("naming")
    trace = result["trace"]
    trace["observerModel"] = MODEL
    for reader in trace["readers"]:
        view = reader["relevance_view"]
        if view.get("prompt") and not view.get("reply"):
            raise ValueError(f"Missing observation for {data['choice']}")
    return data


def publish(folder, calls):
    demo = Demo(ROOT)
    folder.mkdir(exist_ok=True, parents=True)
    for dataset, spec in manifest("")["datasets"].items():
        for method in sorted(spec["methods"], key=lambda m: m != "ice"):
            for key in spec["inputs"]:
                for model in spec["models"]:
                    choice = [dataset, model, method, key]
                    filename = "-".join(choice) + ".gz"
                    data = json.loads(
                        gzip.decompress((STAGING / filename).read_bytes())
                    )
                    if data["choice"] != choice:
                        raise ValueError(filename)
                    payload = encode(finish(demo, data, calls))
                    (folder / filename).write_bytes(payload)
                    print(filename, len(payload), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect", action="store_true", help="Run the pretrained models"
    )
    parser.add_argument(
        "--references",
        action="store_true",
        help="Collect high-response examples for unnamed features",
    )
    parser.add_argument(
        "--export", type=Path, help="Record agent calls and export the selected runs"
    )
    parser.add_argument(
        "--base", help="Write the gallery index using this public URL prefix"
    )
    args = parser.parse_args()
    if args.collect:
        collect()
    if args.references:
        from pretrained.feature_names import prepare

        prepare(ROOT, STAGING)
    if args.export:
        from cxai_demos.language_agent import VisualNamer
        from meeting_observer import LocalCalls
        from pretrained.naming import MODEL, PROJECTOR

        calls = LocalCalls(
            VisualNamer(ROOT / MODEL, ROOT / PROJECTOR).model,
            Path("build/where-observer"),
        )
        try:
            publish(args.export, calls)
        finally:
            calls.close()
    if args.base:
        save_manifest(args.base.rstrip("/") + "/")


if __name__ == "__main__":
    main()
