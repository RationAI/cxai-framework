"""Generate one self-contained HTML file from the same cases as review.ipynb."""

import argparse
import base64
import gzip
import json
from pathlib import Path

import torch
import numpy as np
from cxai_demos.datasets import graphs, text, vehicles
from cxai_demos.language_states import gallery
from cxai_demos.explorer import explorer_datasets
from cxai_demos.word_choice import compare_words, direction_sample, paired_evidence
from cxai_demos.index import VARIANTS
from cxai_demos.review import concept_names, run_pair, score_name, target_choices
from cxai_demos.visual_naming import image_data

from cxai.agents.verbalization import (
    DEFAULT_COVERAGE,
    additive_reference,
    coverage_traces,
    evidence,
)

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "examples/web"
DATASETS = {
    "vehicles": vehicles.dataset,
    "text": text.dataset,
    "graphs": graphs.dataset,
}


def encode(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(type(value))


def compact_maps(sample):
    """Keep dense channel maps losslessly as little-endian float32."""
    for rows in sample["targets"].values():
        for row in rows:
            for name in (
                "native_maps",
                "attribution_maps",
                "concept_maps",
                "relevance_maps",
            ):
                if name in row:
                    field = np.asarray(row[name], dtype="<f4")
                    if not np.isfinite(field).all():
                        raise ValueError(f"nonfinite {name}")
                    row[name] = dict(
                        float32=base64.b64encode(field.tobytes()).decode(),
                        shape=field.shape,
                    )
    return sample


def unpack(value):
    def arrays(obj):
        if "float32" in obj:
            return (
                np.frombuffer(base64.b64decode(obj["float32"]), dtype="<f4")
                .reshape(obj["shape"])
                .tolist()
            )
        return obj

    return json.loads(gzip.decompress(base64.b64decode(value)), object_hook=arrays)


def pack(value):
    # Compress one method at a time so opening a case only inflates its own tensors.
    raw = json.dumps(value, default=encode, allow_nan=False, separators=(",", ":"))
    return base64.b64encode(
        gzip.compress(raw.encode(), compresslevel=5, mtime=0)
    ).decode()


def inventory(original, extended):
    def describe(entry):
        if entry:
            return entry.construction.title + (
                " (native)" if entry.native_scale else ""
            )

    before = original.inventory()
    return [
        [
            slot,
            describe(before.get(slot)),
            describe(entry),
            entry is not before.get(slot),
        ]
        for slot, entry in extended.inventory().items()
        if entry or before.get(slot)
    ]


def sample_data(case, x):
    choices = target_choices(case, x)
    if case.id == "gcexplainer":
        choices = [
            (f"Node {i}", case, graphs.NodeQuery(x, i)) for i in range(len(x.markers))
        ]
    data = {"targets": {}}
    for name, configured, sample in choices:
        original, extended, reports = run_pair(configured, sample)
        if not data["targets"]:
            data.update(
                components=inventory(original, extended),
                concepts=concept_names(case, extended.k),
            )
        data["targets"][name] = [
            dict(
                report, undefined=report.undefined_maps, bias=additive_reference(method)
            )
            for method, report in zip((original, extended), reports, strict=True)
        ]
    return data


def build_data():
    torch.manual_seed(0)
    cases = []
    for case in VARIANTS:
        print(case.name, flush=True)
        samples = {
            key: sample_data(case, x) for key, x in DATASETS[case.domain]().items()
        }
        cases.append(
            {
                "id": case.id,
                "name": case.name,
                "family": case.family,
                "domain": case.domain,
                "paper": case.paper,
                "score": score_name(case),
                "samples": pack(samples),
            }
        )
    return {
        "cases": cases,
        "vehicles": {k: image_data(x) for k, x in vehicles.dataset().items()},
        "text": text.dataset(),
        "languageStates": gallery(
            json.loads((WEB / "language-states.json").read_text())
        ),
        "graphs": {k: graph.markers for k, graph in graphs.dataset().items()},
    }


def example_file(kind, method):
    """Separate fitted blocks, visual names and replays even on identical inputs."""
    suffix = "" if method == "ice" else f"-{method}"
    return WEB / f"{kind}{suffix}.json"


def add_image_examples(method, samples):
    if method == "ice":
        photos = json.loads((WEB / "photos.json").read_text())
        samples.update({k: unpack(v) for k, v in photos.items()})
    patterns = json.loads(example_file("kandinsky", method).read_text())
    samples.update({k: unpack(v) for k, v in patterns["samples"].items()})
    return patterns


def attach_names(samples, patterns, method, triangles=None):
    """Use only the panels for the selected method and fitted components."""
    from cxai.agents.exemplars import block_name

    name_file = example_file("names", method)
    names = json.loads(name_file.read_text()) if name_file.exists() else {}
    contexts = json.loads((WEB / "vehicle-context.json").read_text())
    for key, sample in samples.items():
        if triangles and key in triangles["cases"][method]["samples"]:
            group = triangles["cases"][method]["names"]
            prompt = triangles["prompt"]
            if method in triangles.get("representatives", {}):
                group = dict(group, presence=triangles["representatives"][method])
        elif key in patterns["samples"]:
            group = patterns["names"]
            prompt = patterns["prompt"]
        elif not names:
            continue
        else:
            group = names["photos" if "image" in sample else "vehicles"]
            prompt = names["photo_prompt" if "image" in sample else "prompt"]
        if len(group["presence"]) != len(sample["concepts"]):
            raise ValueError(f"Stale {method} naming panels for {key}")
        sample["naming"] = dict(
            prompt=prompt,
            presence=group["presence"],
            attribution={t: group["attribution"][t] for t in sample["targets"]},
        )
        if method in contexts and key in vehicles.DRAWINGS:
            sample["naming"]["context"] = contexts[method]
        for target, (_, row) in sample["targets"].items():
            for route in ("presence", "attribution", "context"):
                if route not in sample["naming"]:
                    continue
                blocks = sample["naming"][route]
                if route == "attribution":
                    blocks = blocks[target]
                labels = [block_name(i, b["label"]) for i, b in enumerate(blocks)]
                if route == "context" or (blocks and blocks[0].get("consensus")):
                    labels = [
                        label.replace("Block ", "Concept ", 1) for label in labels
                    ]
                source = evidence(row, labels, target, additive_bias=row.get("bias"))
                row["language"][route] = dict(
                    names=labels, source=source, baseline=coverage_traces(source)
                )


def attach_replays(samples, recordings):
    for key, sample in samples.items():
        for target, (_, row) in sample["targets"].items():
            language = row["language"]
            for route in ("provided", "presence", "attribution"):
                item = recordings.get(f"{key}/{target}/{route}")
                if item:
                    branch = language if route == "provided" else language[route]
                    # Earlier replays supplied the reference only in the rule text.
                    source = branch["source"].copy()
                    if "reference" not in item["source"]:
                        source.pop("reference", None)
                    if source != item["source"]:
                        raise ValueError(f"Stale recording for {key}/{target}/{route}")
                    if [t["focus"] for t in branch["baseline"]] != [
                        t["focus"] for t in item["traces"]
                    ]:
                        raise ValueError(f"Stale selections for {key}/{target}/{route}")
                    engine = "numericTrial" if "recorded" in branch else "recorded"
                    branch[engine] = item["traces"]
                    for trace in branch[engine]:
                        note = item.get("notes", {}).get(str(len(trace["stages"])))
                        if note:
                            trace["note"] = note


def attach_comparison(sample, tokens, recording):
    blocks = paired_evidence(sample, tokens)
    pair = dict(blocks=blocks, baseline=compare_words(blocks))
    if recording:
        if recording["blocks"] != blocks:
            raise ValueError(f"Stale paired evidence for {tokens}")
        pair["recorded"] = recording["trace"]
    sample["comparison"] = pair


def annotate_sample(data, case, key, sample):
    for j, (target, rows) in enumerate(sample["targets"].items()):
        positions = None
        if case["domain"] == "text":
            positions = [
                f"Token {i+1} “{word}”" for i, word in enumerate(data["text"][key])
            ]
        elif case["domain"] == "graphs":
            positions = [f"Node {i}" for i in range(len(data["graphs"][key]))]
            if case["id"] == "gcexplainer":
                positions.append(positions.pop(j))
        for row in rows:
            source = evidence(
                row,
                sample["concepts"],
                target,
                additive_bias=row.get("bias"),
                positions=positions,
            )
            row["language"] = dict(source=source, baseline=coverage_traces(source))


def annotate(data):
    """Attach the same inspectable evidence to offline and live runs."""

    word_file = WEB / "recordings-words.json"
    word_runs = json.loads(word_file.read_text()) if word_file.exists() else {}
    data["coverage"] = DEFAULT_COVERAGE
    triangles = json.loads((WEB / "triangles.json").read_text())
    triangles["representatives"] = json.loads(
        (WEB / "representatives.json").read_text()
    )
    highlights = json.loads((WEB / "recordings-highlights.json").read_text())
    for case in data["cases"]:
        samples = unpack(case["samples"])
        method = case["id"]
        if method in triangles["cases"]:
            patterns = {"samples": {}}
            if example_file("kandinsky", method).exists():
                patterns = add_image_examples(method, samples)
                case["patterns"] = patterns["metrics"]
            pairs = {
                k: unpack(v) for k, v in triangles["cases"][method]["samples"].items()
            }
            for key, sample in pairs.items():
                rows = next(iter(sample["targets"].values()))
                data.setdefault("triangleRecovery", {}).setdefault(key, {})[method] = (
                    rows[1]["recovered"]
                )
                if method == "mcd":
                    data.setdefault("triangleResidual", {})[key] = rows[1]["phi"][-1]
            samples.update(pairs)
            if method == "ice":
                photos = [
                    k for k, v in samples.items() if "image" in v and "objects" not in v
                ]
                scenes = {k: samples[k] for k in patterns["samples"]}
                data["datasets"] = explorer_datasets(
                    data, photos, scenes, pairs, triangles["stats"]
                )
        for key, sample in samples.items():
            annotate_sample(data, case, key, sample)
            if method in ("cbllm-gen", "axbench"):
                tokens = data["text"][key]
                attach_comparison(sample, tokens, word_runs.get(f"{method}/{key}"))
                if method == "axbench" and key == "into":
                    trial = json.loads((WEB / "word-trial.json").read_text())
                    if trial["blocks"] != sample["comparison"]["blocks"]:
                        raise ValueError("Stale word trial")
                    sample["comparison"]["trial"] = trial["trace"]
                if method == "axbench":
                    with_direction = direction_sample(tokens, inventory)
                    annotate_sample(data, case, key, with_direction)
                    attach_comparison(
                        with_direction, tokens, word_runs.get(f"direction/{key}")
                    )
                    sample["direction"] = with_direction
        if method in triangles["cases"]:
            attach_names(samples, patterns, method, triangles)
            counting_runs = WEB / "recordings-triangles.json"
            if counting_runs.exists():
                attach_replays(
                    samples, json.loads(counting_runs.read_text()).get(method, {})
                )
            runs = example_file("recordings", method)
            if runs.exists():
                attach_replays(samples, json.loads(runs.read_text()))
            attach_replays(samples, highlights.get(method, {}))
            if method == "crp":
                for sample in pairs.values():
                    compact_maps(sample)
        case["samples"] = pack(samples)
    return data


def render(data):
    page = (WEB / "index.html").read_text()
    for name in ("style.css", "verbalize.js", "states.js", "explorer.js"):
        page = page.replace("{{" + name + "}}", (WEB / name).read_text())
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return page.replace("{{data}}", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/legacy/index.html")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(annotate(build_data())), encoding="utf-8")
    print(f"Wrote {args.output}")
