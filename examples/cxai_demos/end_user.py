"""Signal-based explanations for the toy CB-LLM's recovered next-token score.

Run from the repository root with 'uv run python -m cxai_demos.end_user'.
Add --model path/to/model.gguf for local generation (needs llama-cpp-python).
--model enables naming and reading. The writer and reporter are deterministic.
"""

import argparse

import torch

from cxai import agents
from cxai.agents.verbalization import additive_reference
from cxai_demos.datasets import text
from cxai_demos.text_instances import extend_text_cbllm, text_cbllm

Call = agents.Call

NAME = (
    "Which category includes ALL the high-group peak words? "
    "Give a shared category, not an individual instance. "
    "Respond with the category name only, or unclear if the evidence is insufficient."
)
READ = (
    "Complete the phrase 'is most relevant at' with the peak word(s) and position(s) only. "
    "Do not give a name, score or direction of effect."
)


def signal(tokens, field):
    values = tuple(map(float, field))
    peak = max(values)
    peaks = [f"'{tokens[j]}' ({j + 1})" for j, v in enumerate(values) if v == peak]
    locations = " ".join(
        f"{j}:{word}={value:.4g}"
        for j, (word, value) in enumerate(zip(tokens, values, strict=True), 1)
    )
    return locations, ", ".join(peaks) if len(peaks) < len(tokens) else "uniform"


def name_concept(presence, localization, references, call: Call, m=2):
    """N observes both ends of a fixed sample, independently of the current input."""
    if not 1 <= m <= len(references) // 2:
        raise ValueError("two disjoint reference groups are required")
    ranked = sorted(
        ((float(presence(x)), x) for x in references), key=lambda pair: -pair[0]
    )
    if ranked[0][0] == ranked[-1][0]:
        return "unclear"
    inputs = []
    high_peaks = []
    for group, rows in (("LOW", ranked[-m:]), ("HIGH", ranked[:m])):
        for value, x in rows:
            locations, peaks = signal(x, localization(x))
            if group == "HIGH":
                high_peaks.append(peaks)
            inputs.append(
                f"{group} presence {value:.4g}. Localization: {locations}. PEAK: {peaks}."
            )
    inputs.append("High-group peak words: " + ", ".join(high_peaks))
    return call(NAME, tuple(inputs)).strip() or "unclear"


def read(name, presence, pair, call: Call | None = None):
    tokens, field = pair
    locations, peaks = signal(tokens, field)
    if peaks == "uniform":
        return f"the concept “{name}” has uniform relevance (no location stands out)"
    if call:
        detail = (
            call(
                READ,
                (
                    f"Name: {name}. Presence score: {presence:.4g}.",
                    f"Relevance by token: {locations}. Peak words: {peaks}.",
                ),
            )
            .strip()
            .rstrip(".")
        )
        peaks = detail or peaks
    return f"the concept “{name}” is most relevant at {peaks}"


def explain(method, tokens, names, *, target, threshold=0.75, reader=None):
    """This example requires a scalar additive realization with token localizations."""
    bias = additive_reference(method)
    if bias is None or method.tau is None:
        raise ValueError("expected additive recovery and a relevance rule")
    if len(names) != method.k or not 0 <= threshold <= 1:
        raise ValueError("supply one name per concept and a threshold in [0,1]")
    a = method.attributions(tokens)
    relevance = method.tau(a)
    presence = method.presences(tokens)
    field = method.relevance_localization(tokens)
    if field.shape != (len(tokens), method.k) or a.shape != (method.k,):
        raise ValueError("expected scalar attributions and token-aligned relevance")
    if not torch.allclose(relevance, method.relevances(tokens)):
        raise ValueError("the supplied relevance must agree with tau(a)")

    def describe(i):
        phrase = read(
            names[i], float(presence[i]), (tokens, field[:, i].tolist()), reader
        )
        return {"description": phrase}

    rule = agents.Rule(("Score",), float(bias))
    values = [(v,) for v in a.tolist()]
    trace = agents.explain(
        rule,
        relevance.tolist(),
        values,
        describe,
        threshold=threshold,
    )
    report = agents.report(
        rule, (float(method.predict(tokens)),), values, trace["selected"]
    )
    return "\n".join([target, trace["writer"]["text"], report["text"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Local GGUF path")
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--input", choices=text.dataset(), default="into")
    args = parser.parse_args()
    method = extend_text_cbllm(text_cbllm("cup"))
    names = text.CONCEPTS
    call = None
    if args.model:
        from cxai_demos.language_agent import LocalAgent

        model = LocalAgent(args.model)

        def call(prompt, evidence):
            answer = model(prompt, evidence).strip()
            if prompt == READ:
                print("Reader:", answer, flush=True)
            return answer

        refs = tuple(
            map(
                text.tokenize,
                (
                    "she waited",
                    "she slowly waited",
                    "she poured",
                    "she slowly poured",
                    "she poured tea",
                    "she poured water",
                ),
            )
        )
        names = tuple(
            name_concept(
                lambda u: method.presences(u)[i],
                lambda u: method.concept_localizations(u)[:, i],
                refs,
                call,
            )
            for i in range(method.k)
        )
    x = text.dataset()[args.input]
    print("Input:", " ".join(x))
    print("Names:", names)
    print(
        explain(
            method,
            x,
            names,
            target="next-token logit for 'cup'",
            threshold=args.threshold,
            reader=call,
        )
    )


if __name__ == "__main__":
    main()
