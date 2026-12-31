"""Analyse the exported rows. No framework, model weights or TeX installation needed."""

import csv
import io
import json
from pathlib import Path

HERE = Path(__file__).parent
FILES = ("coding.csv", "guarantees.csv", "examples.csv")


def csv_text(records):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue()


def read_dataset(files):
    """Join on stable method keys. Reject a partial or duplicated comparison."""

    def keyed(name):
        result = {}
        for record in csv.DictReader(io.StringIO(files[name])):
            key = record["key"]
            if not key or key in result:
                raise ValueError(f"{name}: missing or repeated key {key}")
            result[key] = record
        return result

    rows = keyed("coding.csv")
    checks = keyed("guarantees.csv")
    if not rows or rows.keys() != checks.keys():
        raise ValueError("Coding and guarantee keys differ or are empty")
    for key, r in rows.items():
        check = checks[key]
        if check["method"] != r["method"]:
            raise ValueError(f"Mismatched method for {key}")
        r.update(check)
        for field in ("affine_head", "affine_decoder"):
            r[field] = {"True": True, "False": False}[r[field]]
        if r["induced"] == "guaranteed" and r["rule"] == "transfer":
            raise ValueError(f"{key} counted twice")
        if r["condition"] and (r["induced"] == "guaranteed" or r["rule"] == "transfer"):
            raise ValueError(f"Conditional result overlaps primary result for {key}")
    worked = {}
    for item in csv.DictReader(io.StringIO(files["examples.csv"])):
        group = worked.setdefault(item["example"], {})
        if item["quantity"] in group:
            raise ValueError("Duplicate numerical example")
        group[item["quantity"]] = json.loads(item["value"])
    return rows, worked


def load(directory=HERE / "generated"):
    return read_dataset({name: (directory / name).read_text() for name in FILES})


def native(row, field):
    """A native-only slot has no bounded readout at the same position."""
    return all(token.endswith("~") for token in row[field].split("/"))


def has(row, fields):
    """A space-separated list requires all components. A tilde asks for native only."""
    for term in fields.split():
        name = term.rstrip("~")
        if row[name] == "-" or native(row, name) != term.endswith("~"):
            return False
    return True


def recovery_groups(rows):
    groups = {"supplied": [], "extended": [], "conditional": [], "open": []}
    for key, r in rows.items():
        if r["induced"] == "guaranteed":
            group = "supplied"
        elif r["rule"] == "transfer":
            group = "extended"
        elif r["conditional_rule"]:
            group = "conditional"
        else:
            group = "open"
        groups[group].append(key)
    return groups


def totals(rows):
    """Pairs of counts for the supplied components and after specified additions."""

    def count(test):
        return sum(bool(test(r)) for r in rows.values())

    def both(test):
        n = count(test)
        return n, n

    def presence(codes):
        return (
            count(lambda r: r["presence"] in codes and not native(r, "sigma")),
            count(lambda r: r["presence"] in codes),
        )

    groups = recovery_groups(rows)
    added = len(groups["extended"])
    supplied = len(groups["supplied"])
    original = count(lambda r: r["original"] == "guaranteed")
    pairs = count(lambda r: has(r, "Phi rho"))
    upper = count(lambda r: has(r, "Phi rho D"))
    affine = count(lambda r: r["rule"] == "affine")
    return {
        "fidelity": both(lambda r: r["D"] != "-"),
        "reconstruction": both(lambda r: r["reconstruction"] == "guaranteed"),
        "lipschitz": both(lambda r: r["lipschitz"] == "R"),
        "residual": both(lambda r: r["D"] != "-" and r["affine_head"]),
        "attribution": (pairs, pairs + added),
        "upper": (upper, upper + added),
        "recovery": (supplied, supplied + added),
        "original": (
            original,
            original
            + sum(
                rows[k]["reconstruction"] == "guaranteed" for k in groups["extended"]
            ),
        ),
        "affine": (affine, affine + added),
        "presence": presence({"y", "=", "0"}),
        "equal": presence({"=", "0"}),
        "zero": presence({"0"}),
    }


def coverage(rows):
    """Count supplied components by family, with native-only rows kept separate."""
    columns = (
        "sigma",
        "sigma~",
        "D",
        "r",
        "r~",
        "Phi",
        "Phi rho",
        "Phi rho tau",
        "ell",
        "ell~",
        "alpha",
        "alpha~",
        "ellAttr",
        "alphaAttr",
        "ellRel alphaRel",
    )
    groups = {
        family: [r for r in rows.values() if r["family"] == family]
        for family in ("AS", "AU", "PS", "PU")
    }
    return {
        field: {f: sum(has(row, field) for row in group) for f, group in groups.items()}
        for field in columns
    }


def statistics(rows):
    counts = totals(rows)
    values = {
        f"{k}-{stage}": v
        for k, pair in counts.items()
        for stage, v in zip(("before", "after"), pair)
    }
    groups = recovery_groups(rows)
    pu = [r for r in rows.values() if r["family"] == "PU"]
    ante = [r for r in rows.values() if r["family"].startswith("A")]
    all_rows = list(rows.values())
    mapped = [r for r in all_rows if r["ell"] != "-"]
    phi = sum(has(r, "Phi") for r in all_rows)
    added = len(groups["extended"])
    extra = len(groups["conditional"])
    values.update(
        {
            "method-count": len(rows),
            "publication-count": len({r["source"] for r in all_rows}),
            "ante-count": len(ante),
            "ante-exact": sum(r["reconstruction"] == "guaranteed" for r in ante),
            "pu-count": len(pu),
            "pu-map": sum(r["ell"] != "-" for r in pu),
            "pu-both": sum(r["ell"] != "-" and has(r, "sigma") for r in pu),
            "native-count": sum(native(r, "sigma") for r in all_rows),
            "phi-count": phi,
            "phi-extended": phi + added,
            "linear-decoders": sum(r["affine_decoder"] for r in all_rows),
            "map-count": len(mapped),
            "native-with-map": sum(native(r, "sigma") for r in mapped),
            "relevance-count": sum(r["r"] != "-" for r in all_rows),
            "transfer-count": added,
            "extra-count": extra,
            "conditional": values["recovery-after"] + extra,
            "rescaled-equal": values["equal-after"] - values["equal-before"],
            "inexact": values["fidelity-before"] - values["reconstruction-before"],
            "triplets": sum(has(r, "Phi rho tau") for r in all_rows),
        }
    )
    for name in ("direct", "conditional", "unknown", "counterexample"):
        values["block-" + name] = sum(r["block_map"] == name for r in mapped)
        values["score-" + name] = sum(r["score_from_map"] == name for r in mapped)
    return values
