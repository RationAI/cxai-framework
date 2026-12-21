"""Record local language-agent runs on extended image examples."""

import argparse
import json
from functools import lru_cache

from build_explorer import (
    WEB,
    unpack,
    add_image_examples,
    attach_names,
    example_file,
    sample_data,
    inventory,
)
from cxai_demos.datasets import vehicles, text
from cxai_demos.word_choice import compare_words, direction_sample, paired_evidence
from cxai_demos.index import VARIANTS
from cxai_demos.language_agent import LocalAgent

from cxai.agents.verbalization import coverage_traces, evidence
from cxai.agents.exemplars import block_name


def record_words(model):
    """Reuse a reader output only when its entire evidence and prompt match."""
    agent = LocalAgent(model)
    call = lru_cache(None)(agent)
    runs = {}
    try:
        for key, tokens in text.dataset().items():
            for case in ("axbench", "cbllm-gen", "direction"):
                sample = (
                    direction_sample(tokens, inventory)
                    if case == "direction"
                    else sample_data(next(c for c in VARIANTS if c.id == case), tokens)
                )
                blocks = paired_evidence(sample, tokens)
                trace = compare_words(blocks, call)
                runs[f"{case}/{key}"] = dict(blocks=blocks, trace=trace)
    finally:
        agent.model.close()
    (WEB / "recordings-words.json").write_text(
        json.dumps(runs, indent=2, ensure_ascii=False) + "\n"
    )


def record_counting(model):
    """Record the opening scene of each method at every coverage level."""
    data = json.loads((WEB / "triangles.json").read_text())
    stats = data["stats"]
    agent = LocalAgent(model)
    call = lru_cache(maxsize=None)(agent)
    runs = {}
    try:
        for method, case in data["cases"].items():
            if method == "crp":  # 24 channels use the live engine or the rule baseline.
                continue
            key = stats[method]["examples"].get(
                "wrongFlip", stats["examples"]["wrongFlip"]
            )
            sample = unpack(case["samples"][key])
            target, (_, row) = next(iter(sample["targets"].items()))
            blocks = case["names"]["attribution"][target]
            labels = [block_name(i, b["label"]) for i, b in enumerate(blocks)]
            source = evidence(row, labels, target, additive_bias=row["bias"])
            traces = coverage_traces(source, call)
            runs[method] = {
                f"{key}/{target}/attribution": dict(source=source, traces=traces)
            }
            print(method, traces[-1]["summary"], flush=True)
    finally:
        agent.model.close()
    (WEB / "recordings-triangles.json").write_text(
        json.dumps(runs, indent=2, ensure_ascii=False) + "\n"
    )


def record(model, method):
    case = next(case for case in VARIANTS if case.id == method)
    samples = {k: sample_data(case, x) for k, x in vehicles.dataset().items()}
    patterns = add_image_examples(method, samples)
    for sample in samples.values():
        for target, (_, row) in sample["targets"].items():
            row["language"] = dict(
                source=evidence(
                    row, sample["concepts"], target, additive_bias=row.get("bias")
                )
            )
    attach_names(samples, patterns, method)
    agent = LocalAgent(model)
    # Identical vision names and spatial cues can recur across coverage levels.
    call = lru_cache(maxsize=None)(agent)
    output = {}
    for key, sample in samples.items():
        for target, (_, row) in sample["targets"].items():
            lang = row["language"]
            if "objects" in sample:
                if key != "k4":
                    continue
                routes = ("presence", "attribution")
            elif "image" in sample:
                routes = ("provided",)
            else:
                routes = ("provided", "presence", "attribution")
            for route in routes:
                source = (lang if route == "provided" else lang[route])["source"]
                traces = coverage_traces(source, call)
                output[f"{key}/{target}/{route}"] = dict(source=source, traces=traces)
                print(
                    key, target, route, len(traces), traces[-1]["summary"], flush=True
                )
    agent.model.close()
    example_file("recordings", method).write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument(
        "--method", choices=("ice", "mcd", "triangles", "words"), default="ice"
    )
    args = parser.parse_args()
    if args.method == "words":
        record_words(args.model)
    elif args.method == "triangles":
        record_counting(args.model)
    else:
        record(args.model, args.method)
