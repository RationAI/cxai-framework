"""Compute illustrative LaTeX rows on the finite supports in the paper."""

from fractions import Fraction

import torch
from cxai_demos.image_review import mcd
from cxai_demos.variants import ICECoverage, ICEOccurrence, LimitingDCR, SoftTCAV
from cxai_demos.vehicle_instances import vehicle_ice, vehicles
from tables import row

from cxai import completeness, explain
from cxai.components import AffineProbes, Layer, Suffix
from cxai.components.detectors import RuleGate
from cxai.extensions.recipes import FixedScaleNorm
from cxai.methods import DCR, TCAV


def fraction(n):
    return str(Fraction(float(n)).limit_denominator(10000))


def vector(a):
    return "(" + ",".join(f"{float(x):g}" for x in a) + ")"


def vehicle():
    inputs = list(vehicles.dataset().values())
    from dataclasses import replace

    from cxai.methods import ICE

    base = vehicle_ice(0)
    ice = ICE(base.h, base.g, dictionary=replace(base.dictionary, exact_rays=True))
    other = vehicle_ice(1)
    methods = {"ICE": ice, "MCD": mcd()}
    outputs = {k: [explain(m, x) for x in inputs] for k, m in methods.items()}
    original = torch.stack(
        [
            torch.stack((r["f"], other.predict(x)))
            for r, x in zip(outputs["ICE"], inputs)
        ]
    )
    bicycle = (original[:, 0] >= original[:, 1]).double()
    # Coefficients here are multiples of 1/2 by construction. Check before
    # partitioning, since exact equality on raw floats would split ties.
    raw = torch.stack([r["native_scores"] for r in outputs["ICE"]])
    C = (2 * raw).round() / 2
    torch.testing.assert_close(C, raw, rtol=0, atol=1e-12)
    c = (C >= 1).double()
    maps = torch.stack([r["concept_maps"] for r in outputs["ICE"]])
    mask = maps[1, ..., 2]
    occurrence = ICEOccurrence.from_realization(ice).presences(inputs[1])[2]
    coverage = ICECoverage.from_realization(ice).presences(inputs[1])[2]
    torch.testing.assert_close(occurrence, mask.max())
    torch.testing.assert_close(coverage, mask.mean())
    rows = [
        row(
            r"Original score $f(x)$",
            fraction(original[1, 0]),
            r"\textbf{%s}" % fraction(original[2, 0]),
        )
        + r"\midrule"
    ]
    for name, results in outputs.items():
        terms = []
        for i in [1, 2]:
            r = results[i]
            torch.testing.assert_close(r["f"], original[i, 0])
            torch.testing.assert_close(r["recovered"], r["f_A"])
            score = fraction(r["recovered"])
            if i == 2:
                score = r"\mathbf{%s}" % score
            terms.append(r"$%s\to %s$" % (vector(r["phi"]), score))
        rows.append(row(name, *terms))
    readings = [
        row("Occurrence (mask maximum)", "$%s$" % fraction(occurrence)),
        row("Coverage (mask mean)", "$%d/%d$" % (mask.sum(), mask.numel())),
    ]
    partitions = [
        row("Model decision", *("Bicycle" if y else "Motorcycle" for y in bicycle)),
        row("Representation $C(x)$", *("$" + vector(v) + "$" for v in C)),
        row("Reported presences $c(x)$", *("$" + vector(v) + "$" for v in c)),
    ]
    data = {
        "binary": completeness(C, c, bicycle),
        "mask_sizes": maps.sum((1, 2)).int().tolist(),
        "coverage": completeness(C, maps.mean((1, 2)), bicycle),
        "logits": original.tolist(),
    }
    return {
        "vehicle": "\n".join(rows),
        "mask": "\n".join(readings),
        "partition": "\n".join(partitions),
    }, data


def examples():
    tables, data = vehicle()
    z = torch.tensor(
        [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.double
    )
    f = (1 - z[:, 0] + z[:, 1]) / 2
    display = FixedScaleNorm(size=(1, 1), scale=0.5)
    c = torch.stack([display(v.view(1, 1, -1)).max() for v in z])
    tables["pairs"], data["pairs"] = pairs(z, c, f)
    m = completeness(z, c, f)
    tcav = TCAV(
        Layer(lambda v: v),
        Suffix(lambda v: (1 - v[0] + v[1]) / 2),
        AffineProbes(z.new_tensor([[0.0, 1.0]]), z.new_tensor([2.0])),
    )
    soft = SoftTCAV.from_realization(tcav)
    margin = torch.stack([tcav.C_i(v, 0) for v in z])
    decisions = torch.stack([tcav.presences(v)[0] for v in z])
    confidence = torch.stack([soft.presences(v)[0] for v in z])
    data["four_states"] = {
        "MCD": m,
        "TCAV": completeness(margin, decisions, f),
        "sigmoid": completeness(margin, confidence, f),
    }
    tables["leakage-table"] = "\n".join(
        four_state_table(z, c, f, margin, data["four_states"])
    )
    tables["four-states"] = "\n".join(
        [
            row("MCD vector", *("$" + vector(v) + "$" for v in z)),
            row("Our activation", *("$" + fraction(v) + "$" for v in c)),
            row("Prediction", *(r"\textbf{%d}" % y for y in f)) + r"\midrule",
            row(
                r"\multicolumn{4}{@{}l}{Best error from the vector}",
                "$" + fraction(m["RCE"]) + "$",
            ),
            row(
                r"\multicolumn{4}{@{}l}{Best error from presence}",
                "$" + fraction(m["PCE"]) + "$",
            ),
            row(
                r"\multicolumn{4}{@{}l}{Predictive information lost}",
                fraction(m["leakage_bits"]) + " bit",
            ),
        ]
    )
    w = torch.tensor([[0.8, 0.6, 0.9]], dtype=torch.double)
    rule = RuleGate(
        lambda x: torch.ones_like(x[-1]), lambda x: torch.full_like(x[-1], 0.5)
    )
    base = DCR(Layer(lambda x: x), w.shape[-1], rule)
    limiting = LimitingDCR.from_realization(base)
    a = limiting.attributions(w)
    r = limiting.relevances(w)
    torch.testing.assert_close(base.predict(w), limiting.recover_from_attributions(w))

    def highlight(values):
        return [
            r"\textbf{%s}" % v if mark else v
            for mark, v in zip(r, [f"{float(v):g}" for v in values])
        ]

    tables["dcr"] = "\n".join(
        [
            row(r"Relevance gate $q_i$", *(f"{v:g}" for v in base.relevances(w))),
            row(r"Agreement $\delta_i$", *(f"{v:g}" for v in w[0])) + r"\midrule",
            row(r"\textcolor{MethodLink}{Our attribution $a_i$}", *highlight(a)),
            row(r"\textcolor{MethodLink}{Our relevance $\tilde r_i$}", *highlight(r))
            + r"\bottomrule",
        ]
    )
    tables["minimum"] = f"{limiting.recover_from_attributions(w):g}"
    return tables, data


def pairs(z, c, f):
    """Two-point experiments. A constant score has zero information under every conditioning."""
    from tables import ref

    patch = torch.tensor(
        [[[0.9, 0.2], [0.1, 0.8]], [[0.2, 0.9], [0.8, 0.1]]], dtype=torch.double
    )
    maxima = patch.amax(-1)
    scores = maxima @ torch.tensor([2.0, 1.0], dtype=patch.dtype)

    def decimal(x):
        return f"{float(x):g}".lstrip("0") if 0 < x < 1 else f"{float(x):g}"

    def mat(v):
        def cell(x, peak):
            value = decimal(x)
            return r"\mathbf{%s}" % value if x == peak else value

        return (
            r"\left(\begin{smallmatrix}"
            + r"\\".join("&".join(cell(x, block.max()) for x in block) for block in v)
            + r"\end{smallmatrix}\right)"
        )

    records = {}
    lines = []
    for name, C, activation, prediction, display, shared in [
        (
            "pipnet",
            patch,
            maxima,
            scores,
            r",\ ".join(map(mat, patch)),
            "(" + ",".join(map(decimal, maxima[0])) + ")",
        ),
        (
            "mcd",
            z[:2],
            c[:2],
            f[:2],
            r",\ ".join(vector(v).replace("(1,", "(+1,") for v in z[:2]),
            fraction(c[0]),
        ),
    ]:
        torch.testing.assert_close(activation[0], activation[1])
        metrics = completeness(C, activation, prediction)
        if prediction[0] == prediction[1]:
            metrics["leakage_bits"] = 0.0
        records[name] = metrics
        bits = metrics["leakage_bits"]
        lines.append(
            row(
                ref(name),
                "$" + display + "$",
                "$" + shared + "$",
                "$" + r",\ ".join(map(decimal, prediction)) + "$",
                "$" + fraction(metrics["RCE"]) + "$",
                "$" + fraction(metrics["PCE"]) + "$",
                fraction(bits) + (" bit" if bits == 1 else " bits"),
            )
        )
    return "\n".join(lines), records


def four_state_table(z, c, f, margin, metrics):
    def error(value):
        if abs(value**2 - 1 / 8) < 1e-14:
            return r"$1/\sqrt{8}$"
        return "$" + fraction(value) + "$"

    def activation(label, values, key):
        record = metrics[key]
        bits = record["leakage_bits"]
        unit = " bits" if bits == 0 else " bit"
        return row(
            r"\quad " + label,
            *("$" + v + "$" for v in values),
            error(record["RCE"]),
            error(record["PCE"]),
            ("$" + fraction(bits) + "$" if bits % 1 else str(int(bits))) + unit,
        )

    yield (
        row(
            "Block or presence",
            *(f"$f(t_{i})={int(value)}$" for i, value in enumerate(f, 1)),
            r"$\repcomp$",
            r"$\prescomp$",
            "Leakage",
        )
        + r"\midrule"
    )
    yield row("MCD block $C(x)$", *("$" + vector(v) + "$" for v in z))
    yield activation("Our activation", map(fraction, c), "MCD") + r"\midrule"
    yield row("TCAV margin $C(x)$", *("$" + fraction(v) + "$" for v in margin))
    yield activation(
        "Sigmoid alternative",
        (r"\sigma_{\rm sig}(%s)" % fraction(v) for v in margin),
        "sigmoid",
    )
    yield (
        activation("Separator decision", (str(int(v > 0)) for v in margin), "TCAV")
        + r"\bottomrule"
    )
