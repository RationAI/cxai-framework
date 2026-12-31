"""Typeset numerical examples after reloading their measured values."""

from fractions import Fraction

from .tables import ref, row


def fraction(n):
    return str(Fraction(float(n)).limit_denominator(10000))


def vector(a):
    return "(" + ",".join(f"{float(x):g}" for x in a) + ")"


def example_tables(methods, data):
    v = data["vehicle"]
    original = v["logits"]
    bicycle = v["decisions"]
    C, c = v["C"], v["c"]
    occurrence = v["occurrence"]
    rows = [
        row(
            r"Original score $f(x)$",
            fraction(original[1][0]),
            r"\textbf{%s}" % fraction(original[2][0]),
        )
        + r"\midrule"
    ]
    for name in ("ICE", "MCD"):
        results = v[name]
        terms = []
        for i in [1, 2]:
            r = results[i]
            score = fraction(r["recovered"])
            if i == 2:
                score = r"\mathbf{%s}" % score
            terms.append(r"$%s\to %s$" % (vector(r["terms"]), score))
        rows.append(row(name, *terms))
    readings = [
        row("Occurrence (mask maximum)", "$%s$" % fraction(occurrence)),
        row("Coverage (mask mean)", "$%d/%d$" % (v["mask_sizes"][1][2], v["pixels"])),
    ]
    partitions = [
        row("Model decision", *("Bicycle" if y else "Motorcycle" for y in bicycle)),
        row("Representation $C(x)$", *("$" + vector(v) + "$" for v in C)),
        row("Reported presences $c(x)$", *("$" + vector(v) + "$" for v in c)),
    ]

    tables = {
        "vehicle": "\n".join(rows),
        "mask": "\n".join(readings),
        "partition": "\n".join(partitions),
    }
    descriptions = [
        "Bicycle",
        "Bicycle with helmet",
        "Bicycle with helmet and basket",
        "Motorcycle with helmet",
    ]
    tables["vehicle-inputs"] = "\n".join(
        row(
            "$x_%d$" % i,
            desc,
            "$" + vector(block) + "$",
            fraction(basket),
            "$" + vector(logits) + "$",
            "$" + vector(induced) + "$",
        )
        for i, (desc, block, basket, logits, induced) in enumerate(
            zip(
                descriptions, C, v["basket"], original, v["pooled_logits"], strict=True
            ),
            1,
        )
    )
    group_rows = []
    for block, groups in v["score_groups"].items():
        mse = sum(g["squared_error"] for g in groups) / len(original)
        for group in groups:
            if len(group["indices"]) > 1:
                group_rows.append(
                    row(
                        f"${block}$",
                        r"$\{%s\}$" % ",".join(map(str, group["indices"])),
                        "$(%s)$" % ",".join(map(fraction, group["mean"])),
                        "$%s$" % fraction(group["squared_error"]),
                        r"$\sqrt{%s}\approx%.2f$" % (fraction(mse), mse**0.5),
                    )
                )
    tables["vehicle-groups"] = "\n".join(group_rows)
    tables["vehicle-leakage"] = f"{v['binary']['leakage_bits']:.3f}"
    for part, counts in zip(
        ("wheel", "pedal", "helmet"), zip(*v["mask_sizes"]), strict=True
    ):
        tables[part + "-pixels"] = vector(counts)
    states = data["four_states"]
    z, c, f, margin, m = (states[k] for k in ("states", "c", "f", "margin", "MCD"))
    tables["pairs"] = pairs(methods, data)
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

    d = data["dcr"]
    a, r = d["terms"], d["relevance"]

    def highlight(values):
        return [
            r"\textbf{%s}" % v if mark else v
            for mark, v in zip(r, [f"{float(v):g}" for v in values])
        ]

    tables["dcr"] = "\n".join(
        [
            row(r"Relevance gate $q_i$", *(f"{v:g}" for v in d["gates"])),
            row(r"Agreement $\delta_i$", *(f"{v:g}" for v in d["agreement"]))
            + r"\midrule",
            row(r"\textcolor{MethodLink}{Our attribution $a_i$}", *highlight(a)),
            row(r"\textcolor{MethodLink}{Our relevance $\tilde r_i$}", *highlight(r))
            + r"\bottomrule",
        ]
    )
    tables["minimum"] = f"{d['score']:g}"

    return tables


def pairs(methods, data):
    def decimal(x):
        return f"{float(x):g}".lstrip("0") if 0 < x < 1 else f"{float(x):g}"

    def mat(v):
        def cell(x, peak):
            value = decimal(x)
            return r"\mathbf{%s}" % value if x == peak else value

        return (
            r"\left(\begin{smallmatrix}"
            + r"\\".join("&".join(cell(x, max(block)) for x in block) for block in v)
            + r"\end{smallmatrix}\right)"
        )

    lines = []
    for name in ("pipnet", "mcd"):
        metrics = data[name]
        C, activation, prediction = (metrics[k] for k in ("C", "c", "f"))
        if isinstance(activation[0], list):
            display = r",\ ".join(map(mat, C))
            shared = "(" + ",".join(map(decimal, activation[0])) + ")"
        else:
            display = r",\ ".join(map(vector, C))
            shared = fraction(activation[0])
        bits = metrics["leakage_bits"]
        lines.append(
            row(
                ref(methods, name),
                "$" + display + "$",
                "$" + shared + "$",
                "$" + r",\ ".join(map(decimal, prediction)) + "$",
                "$" + fraction(metrics["RCE"]) + "$",
                "$" + fraction(metrics["PCE"]) + "$",
                fraction(bits) + (" bit" if bits == 1 else " bits"),
            )
        )
    return "\n".join(lines)


def four_state_table(z, c, f, margin, metrics):
    def error(value):
        square = Fraction(value**2).limit_denominator(10000)
        if square.numerator == 1 and Fraction(fraction(value)) ** 2 != square:
            return r"$1/\sqrt{%d}$" % square.denominator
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
        activation(
            "Separator decision", (str(int(v)) for v in metrics["decisions"]), "TCAV"
        )
        + r"\bottomrule"
    )
