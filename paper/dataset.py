"""Evaluate classes once. The publisher and notebook subsequently read only these CSVs."""

import json
from dataclasses import asdict

from cxai_demos.components import specifications
from cxai_demos.references import doc_field

from cxai import exact_induced_recovery, exact_original_recovery, exact_reconstruction

from .analysis import csv_text
from .assessment import assess
from .examples import examples
from .notation import BIBKEYS, coding


def evaluate_classes():
    components, checks = [], []
    for i, spec in enumerate(specifications(), 1):
        method = spec.method
        record = coding(spec, i)
        components.append(
            dict(
                key=spec.key,
                **record,
                implementation=spec.implementation,
                source=doc_field(method, "Citation"),
                bibkey=BIBKEYS[spec.key],
            )
        )
        a = assess(method)
        fields = asdict(a)
        for key in ("exact_state", "decoder", "recovery", "induced", "native"):
            del fields[key]  # Already recorded as a check or component.
        for key in ("extensions", "modifications"):
            fields[key] = ", ".join(fields[key])
        checks.append(
            dict(
                key=spec.key,
                method=record["method"],
                reconstruction=exact_reconstruction(method).value,
                induced=exact_induced_recovery(method).value,
                original=exact_original_recovery(method).value,
                **fields,
                reason=a.reason,
            )
        )
    return components, checks


def export():
    components, checks = evaluate_classes()
    numerical = [
        dict(example=group, quantity=name, value=json.dumps(value, allow_nan=False))
        for group, values in examples().items()
        for name, value in values.items()
    ]
    return {
        "coding.csv": csv_text(components),
        "guarantees.csv": csv_text(checks),
        "examples.csv": csv_text(numerical),
    }
