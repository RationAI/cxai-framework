"""Vehicle gallery using the review notebook's fitted instances and extensions."""

from math import isclose

import torch

from cxai.agents.verbalization import evidence

from meeting_realizations import original_report
from build_explorer import sample_data, image_data, pack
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


def heatmaps(field):
    """Render the whole field on a shared symmetric scale across concepts."""
    peak = float(field.abs().max())
    scaled = field.movedim(-1, 0) / (peak or 1)
    # White at zero, blue for positive values, red for negative values.
    positive = field.new_tensor([0.11, 0.26, 0.78])
    negative = field.new_tensor([0.8, 0.13, 0.09])
    ink = torch.where(scaled[..., None] < 0, negative, positive)
    images = 1 - scaled.abs()[..., None] * (1 - ink)
    return dict(peak=peak, images=[image_data(image) for image in images])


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
        original={
            key: value
            for key, value in original_report(original).items()
            if key not in ("C", "reconstructed") and not key.endswith("_maps")
        },
        originalNumeric=pack(original_report(original)),
        originalMaps={
            key: heatmaps(value.float())
            for key, value in original.items()
            if key.endswith("_maps")
        },
        scores=scores,
        answer=answer,
        reference=reference,
        terms=terms,
        recovered=recovered,
        measures={
            key: row[key].tolist()
            for key in ("native_scores", "native_relevance", "original_relevance", "r")
            if key in row
        },
        maps={
            key: heatmaps(row[key])
            for key in (
                "native_maps",
                "concept_maps",
                "attribution_maps",
                "relevance_maps",
            )
            if key in row
        },
        undefined=row["undefined"],
        # Keep the numerical output separate from the display heatmaps and agent labels.
        numeric=pack(
            {key: value for key, value in row.items() if key not in ("f", "z")}
        ),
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
    # Match the recording's reduction order when fitting the Net2Vec decoder.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        return _build_vehicles()
    finally:
        torch.set_num_threads(threads)


def _build_vehicles():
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
