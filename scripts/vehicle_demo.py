"""Vehicle gallery using the review notebook's fitted instances and extensions."""

import json
from math import isclose

from cxai.verbalization import evidence

from build_explorer import WEB, sample_data
from cxai_demos.datasets import vehicles
from cxai_demos.index import VARIANTS
from cxai_demos.review import score_name

SHARED = ("ice", "mcd", "tcav", "crp", "cbm-logits")
# Dominant axes of the illustrative parameter sets in image_review.py.
# A direction can mix features and need not detect a literal part.
PATTERNS = ("Wheel pattern", "Pedal pattern", "Helmet pattern")
SPECIAL_NAMES = {
    "car": ("Red channel pattern", "Green channel pattern", "Blue channel pattern"),
    "cbm-zero": (*PATTERNS, "Combined parts"),
    "hu-mcd": (*PATTERNS[:2], "Residual"),
}


def vehicle_case(case, image):
    sample = sample_data(case, image)
    scores = {}
    for i, (name, (original, _)) in enumerate(sample["targets"].items()):
        score = original["f"]
        # FACE returns both probabilities even when explaining just one.
        scores[name] = float(score[i] if case.id == "face" else score)
    answer = max(scores, key=scores.get)
    original, row = sample["targets"][answer]
    labels = (
        sample["concepts"]
        if case.id in SHARED
        else SPECIAL_NAMES.get(case.id, PATTERNS)
    )
    terms = [
        dict(name=name, value=float(value), presence=float(presence))
        for name, value, presence in zip(
            labels[: len(row["phi"])], row["phi"], row["c"], strict=True
        )
    ]
    if case.id in SHARED and case.id != "cbm-logits":
        fields = evidence(row, labels, answer)["groups"].get("Attribution map")
        if fields:
            for term, field in zip(terms, fields, strict=True):
                if abs(term["value"]) > 1e-10 and field["value"]:
                    term["location"] = field["text"].replace(
                        "bottom left and bottom right", "both lower corners"
                    )
    reference = row["bias"]
    values = [t["value"] for t in terms]
    recovered = min(values) if case.id == "dcr" else reference + sum(values)
    if not isclose(recovered, float(row["recovered"]), abs_tol=1e-7):
        raise ValueError(f"Incorrect recovery for {case.id}")
    return dict(
        scores=scores,
        answer=answer,
        reference=reference,
        terms=terms,
        recovered=recovered,
        added="phi" not in original or "recovered" not in original,
    )


def vehicle_methods():
    cases = [v for v in VARIANTS if v.domain == "vehicles"]
    ordered = sorted(
        cases,
        key=lambda v: (
            SHARED.index(v.id) if v.id in SHARED else len(SHARED),
            v.name.lower(),
        ),
    )
    return {
        v.id: dict(name=v.name, shared=v.id in SHARED, score=score_name(v))
        for v in ordered
    }


RECORDINGS = WEB / "talk/vehicle-agents.json"


def vehicle_run(entry, agent):
    """Use only the named terms and their recovery rule, without either classifier score."""
    minimum = entry["reference"] is None
    rule = (
        "The minimum gated truth value determines the score."
        if minimum
        else "Each value is a signed contribution to the same score."
    )
    readers = []
    for term in entry["terms"]:
        value = term["value"]
        if not minimum and abs(value) < 1e-10:
            continue
        detail = (
            f"Gated truth value {value:.4g}"
            if minimum
            else f"Signed contribution {value:+.4g}"
        )
        inputs = [f"Concept: {term['name']}.", detail]
        if "location" in term:
            inputs.append(term["location"])
        question = "Return only the exact concept name, any listed locations and the number with its sign. Use one short phrase."
        readers.append(
            dict(inputs=inputs, question=question, raw=agent(question, tuple(inputs)))
        )
    inputs = [rule, *(reader["raw"] for reader in readers)]
    question = (
        "List the concepts by name and state which has the lowest truth value."
        if minimum
        else "Combine the reports into one natural sentence about the score. Use each part name as the subject and keep all locations and signed numbers. Use the plural for wheels. No lists, arithmetic or commentary."
    )
    writer = dict(inputs=inputs, question=question, raw=agent(question, tuple(inputs)))
    return dict(readers=readers, writer=writer)


def build_vehicles(drawings):
    images = vehicles.dataset()
    recordings = json.loads(RECORDINGS.read_text())
    for case in VARIANTS:
        if case.domain != "vehicles":
            continue
        for key, image in images.items():
            entry = vehicle_case(case, image)
            drawing = drawings[key]
            if case.id in SHARED:
                for name, value in entry["scores"].items():
                    if not isclose(value, drawing["scores"][name], abs_tol=1e-7):
                        raise ValueError(f"{case.id} changed the shared classifier")
                trace = recordings[f"{case.id}/{key}"]
                replies = iter([*trace["readers"], trace["writer"]])
                expected = vehicle_run(entry, lambda q, inputs: next(replies)["raw"])
                if expected != trace:
                    raise ValueError(f"Stale vehicle recording for {case.id}/{key}")
                entry["trace"] = trace
            drawing[case.id] = entry
    return drawings


if __name__ == "__main__":
    import argparse
    from functools import lru_cache
    from cxai_demos.language_agent import LocalAgent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    agent = LocalAgent(parser.parse_args().model)
    call = lru_cache(None)(agent)
    traces = {}
    try:
        for case in VARIANTS:
            if case.id not in SHARED:
                continue
            for key, image in vehicles.dataset().items():
                trace = vehicle_run(vehicle_case(case, image), call)
                traces[f"{case.id}/{key}"] = trace
                print(case.id, key, trace["writer"]["raw"], flush=True)
        RECORDINGS.write_text(json.dumps(traces, indent=2, ensure_ascii=False) + "\n")
    finally:
        agent.model.close()
