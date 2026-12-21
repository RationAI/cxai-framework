"""Identify the evidence available before and after each explicit demo extension."""

from math import fsum

COMMON = ("c", "r", "relevance_maps", "phi", "recovered")
REQUIRES = {"blind": COMMON, "peaks": COMMON, "observer": (*COMMON, "concept_maps")}


def original_report(output):
    """Keep the original numbers, including native scores, before adaptation."""
    return {
        key: value.tolist() if hasattr(value, "tolist") else value
        for key, value in output.items()
        if key not in ("z", "undefined") and value is not None
    }


def original(choice, row):
    dataset, _, method, _ = choice
    if dataset == "pairs":
        # ICE operates on pair and diamond features. Locating the shapes in
        # input coordinates requires the extra tile masks from the detector.
        concepts = row["concepts"]
        values = [c["value"] for c in concepts]
        return dict(
            C=[c["representation"] for c in concepts],
            native_scores=[c["activation"] for c in concepts],
            native_relevance=values,
            phi=values,
            bias=row["bias"],
            reconstructed=row["reconstructed"],
            recovered=fsum([row["bias"], *values]),
            f_A=row["f_A"],
        )
    if dataset == "birds":
        return dict(
            native_scores=row["z"],
            native_relevance=list(map(abs, row["phi"])),
            phi=row["phi"],
            recovered=row["recovered"],
            f_A=row["f_A"],
            weight=row["weight"],
            bias=row["bias"],
            logits=row["logits"],
        )
    if dataset == "digits":
        out = row["output"]
        keep = (
            ("C", "c", "reconstructed", "f_A")
            if method == "cbm"
            else tuple(k for k in out if k != "by_side")
        )
        return {key: out[key] for key in keep if key in out}
    return row["original"]


def available(report):
    """For a joint explanation require the same component for both targets."""
    reports = report if isinstance(report, list) else [report]
    return set.intersection(
        *({k for k, v in out.items() if v is not None} for out in reports)
    )


def extended_inputs(choice, row):
    dataset, _, method, _ = choice
    if dataset == "vehicles":
        from build_explorer import unpack

        out = unpack(row["numeric"])
        keys = available(out)
        if "relevance_maps" in keys:
            # prepare() checks that the pixel masses recover the selection relevance.
            keys.add("r")
        return keys
    if dataset == "birds":
        return available(row)
    if dataset == "words":
        return available(row["outputs"])
    if dataset == "digits":
        keys = available(row["output"])
        if "phi" in keys:
            keys.add("r")
        if "by_side" in keys:
            keys.add("relevance_maps")
        if method == "cbm" and "c" in keys:
            keys.add("concept_maps")
        if method == "ice" and "native_scores" in keys:
            keys.add("c")
        return keys
    if dataset == "pairs":
        keys = set()
        concepts = row["concepts"]
        if concepts and all(t.get("support") is not None for t in concepts):
            keys.update(("concept_maps", "c"))
        if concepts and all(t.get("relevance") is not None for t in concepts):
            keys.update(("relevance_maps", "r"))
        if concepts and all(t.get("value") is not None for t in concepts):
            keys.add("phi")
            if row.get("bias") is not None:
                keys.add("recovered")
        return keys
    raise ValueError("Unknown demo dataset")


def original_keys(choice, row):
    return available(original(choice, row)) | set(row.get("originalMaps", {}))


def missing(choice, row, agent, *, extended):
    keys = extended_inputs(choice, row) if extended else original_keys(choice, row)
    # Context changes how the blind observer sees the same inputs.
    return [
        key
        for key in REQUIRES["blind" if agent in ("context", "located") else agent]
        if key not in keys
    ]


def describe(choice, row):
    row["original"] = original(choice, row)
    row["missing"] = {
        version: {
            name: [k for k in required if k not in keys]
            for name, required in REQUIRES.items()
        }
        for version, keys in (
            ("original", original_keys(choice, row)),
            ("extended", extended_inputs(choice, row)),
        )
    }
