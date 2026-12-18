"""Vehicle gallery using the review notebook's fitted instances and extensions."""

from math import isclose

from cxai.verbalization import evidence

from build_explorer import sample_data, image_data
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


def build_vehicles():
    images = vehicles.dataset()
    drawings = {}
    for key, image in images.items():
        drawing = dict(
            image=image_data(image),
            label="Motorcycle"
            if vehicles.DRAWINGS[key].get("motorcycle")
            else "Bicycle",
        )
        for case in VARIANTS:
            if case.domain != "vehicles":
                continue
            entry = vehicle_case(case, image)
            if case.id in SHARED:
                shared = drawing.setdefault("scores", entry["scores"])
                if any(
                    not isclose(value, shared[name], abs_tol=1e-7)
                    for name, value in entry["scores"].items()
                ):
                    raise ValueError(f"{case.id} changed the shared classifier")
            drawing[case.id] = entry
        drawings[key] = drawing
    return drawings
