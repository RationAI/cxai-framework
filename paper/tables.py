"""ICML table bodies. Typesetting and abbreviations stay in the paper."""

from pathlib import Path

from notation import (
    COLUMNS,
    KEY,
    LABELS,
    SPACE_CODES,
    SPACE_TEX,
    Symbol,
    family,
    marks,
    symbol,
    title,
)

from cxai.components.channels import identity
from cxai.evaluation.guarantees import Rule
from cxai.review import compare, specifications

HERE = Path(__file__).parent
FAMILIES = {
    "AS": "instantiations",
    "AU": "learned",
    "PS": "detection",
    "PU": "discovery",
}
NAMES = [
    "Supervised ante-hoc",
    "Unsupervised ante-hoc",
    "Supervised post-hoc",
    "Unsupervised post-hoc",
]
SPECS = {s.key: s for s in specifications()}
ORDER = tuple(SPECS)
RESULTS = compare()
DASH = r"\textemdash"


def ref(key):
    return r"\instantiationref{%s}{%s}" % (key, title(SPECS[key]))


def row(*cells):
    return " & ".join(map(str, cells)) + r"\\"


def entry(op):
    name = LABELS[op.key][0]
    if op.absolute:
        name = f"|{name}|"
    flags = "G" * op.grid + r"\ddagger" * op.native
    return name + (r"$^{%s}$" % flags if flags else "")


def cells(s):
    def group(*slots):
        values = []
        for slot in slots:
            entries = s.entries(COLUMNS[slot])
            values.extend(
                [entry(symbol(e, s, COLUMNS[slot])) for e in entries] or [DASH]
            )
        return ", ".join(values) if any(v != DASH for v in values) else DASH

    def space(field):
        code = SPACE_CODES[getattr(s, field)]
        return SPACE_TEX.get(code, code)

    fields = [
        ref(s.key),
        space("X"),
        space("Y"),
        space("Z"),
        group("h"),
        group("g"),
        space("Vi"),
        group("Ei", "sigma"),
        group("A"),
        group("r"),
        group("Phi", "rho", "tau"),
        group("ell", "alpha"),
    ]
    if family(s)[0] == "P":
        fields.append(group("ellAttr", "alphaAttr"))
    return fields


def mark(code):
    if code == "-":
        return DASH
    if code == "-r":
        return DASH + r"${}^{r}$"
    value = code.rstrip("*")
    symbol = {
        "y": r"\checkmark",
        "0": "0",
        "=": "{=}" if code.endswith("*") else "=",
    }.get(value, r"\mathsf " + value)
    return "$" + symbol + "^{+}" * code.endswith("*") + "$"


def coverage():
    groups = [[s for s in SPECS.values() if family(s) == f] for f in FAMILIES]
    a, b, c, d = map(len, groups)
    yield rf"& \multicolumn{{2}}{{c}}{{Ante-hoc ({a+b})}} & \multicolumn{{2}}{{c}}{{Post-hoc ({c+d})}} & All\\"
    yield r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
    yield row(
        "Component", f"S ({a})", f"U ({b})", f"S ({c})", f"U ({d})", f"({a+b+c+d})"
    )
    yield r"\midrule"
    for label, field in [
        (r"Bounded activation $\sigma_i$", "sigma"),
        (r"Native activation $\sigma_i^\ddagger$", "sigma~"),
        ("Autoencoder $A$", "A"),
        ("Bounded relevance $r$", "r"),
        (r"Native relevance $r^\ddagger$", "r~"),
        (r"Attribution $\Phi$", "Phi"),
        (r"Recovery $\rho$ on $\Phi$", "Phi rho"),
        (r"Full triplet $(\Phi,\rho,\tau)$", "Phi rho tau"),
        (r"Bounded concept map $\ell_i$", "ell"),
        (r"Native concept map $\ell_i^\ddagger$", "ell~"),
        (r"Bounded aggregator $\alpha_i$", "alpha"),
        (r"Native aggregator $\alpha_i^\ddagger$", "alpha~"),
        (r"Attribution map $\ell_{\rm attr}$", "ellAttr"),
        (r"Attribution aggregator $\alpha_{\rm attr}$", "alphaAttr"),
        (r"Relevance pair $(\ell_{\rm rel},\alpha_{\rm rel})$", "ellRel alphaRel"),
    ]:

        def has(s):
            return all(
                s.entries(COLUMNS[f.rstrip("~")])
                and s.native_only(COLUMNS[f.rstrip("~")]) == f.endswith("~")
                for f in field.split()
            )

        counts = [sum(map(has, g)) for g in groups]
        yield row(
            label,
            *(r"\profilecell{%d}{%d}" % (n, len(g)) for n, g in zip(counts, groups)),
            sum(counts),
        )


def totals():
    results = list(RESULTS.values())

    def count(f):
        return sum(bool(f(a)) for a in results)

    def both(f):
        n = count(f)
        return n, n

    def presence(accepted):
        return count(lambda a: a.presence in accepted and not a.native), count(
            lambda a: a.presence in accepted
        )

    return {
        "fidelity": both(lambda a: a.decoder),
        "reconstruction": both(lambda a: a.exact_state),
        "lipschitz": both(lambda a: a.lipschitz == "R"),
        "residual": both(lambda a: a.decoder and a.affine_head),
        "attribution": (
            count(lambda a: a.recovery),
            count(lambda a: a.recovery or a.rule == "transfer"),
        ),
        "upper": (
            count(lambda a: a.recovery and a.decoder),
            count(lambda a: a.decoder and (a.recovery or a.rule == "transfer")),
        ),
        "recovery": (
            count(lambda a: a.induced),
            count(lambda a: a.induced or a.rule == "transfer"),
        ),
        "original": (
            count(lambda a: a.induced and a.exact_state),
            count(lambda a: (a.induced or a.rule == "transfer") and a.exact_state),
        ),
        "affine": (
            count(lambda a: a.rule == "affine"),
            count(lambda a: a.rule in {"affine", "transfer"}),
        ),
        "presence": presence("y=0"),
        "equal": presence("=0"),
        "zero": presence("0"),
    }


def guarantee_table():
    counts = totals()
    for line in (HERE / "guarantees.tex").read_text().splitlines():
        if line.startswith("\\"):
            yield line
        else:
            field, description = line.split(" ", 1)
            before, after = counts[field]
            yield row(
                description,
                before,
                after if before == after else r"\textbf{%d}" % after,
            )


def architecture():
    def stats(keys):
        return [
            sum(SPECS[k].operation("D") is identity for k in keys),
            sum(RESULTS[k].affine_head for k in keys),
            sum(RESULTS[k].affine_decoder for k in keys),
            sum(RESULTS[k].affine_head and RESULTS[k].affine_decoder for k in keys),
        ]

    for name, (code, anchor) in zip(NAMES, FAMILIES.items()):
        keys = [k for k in ORDER if family(SPECS[k]) == code]
        yield row(
            r"\hyperref[fig:literature-%s]{%s}" % (anchor, name),
            *stats(keys),
            ", ".join(ref(k) for k in keys if SPECS[k].operation("phi")),
        )
    n = sum(bool(s.operation("phi")) for s in SPECS.values())
    yield row(r"\midrule All methods", *stats(ORDER), f"{n} methods") + r"\bottomrule"


def names(keys, notes=None):
    return ", ".join(ref(k) + (notes or {}).get(k, "") for k in keys)


def transfer():
    for key, label in [
        ("affine", "Affine block terms"),
        ("pooled", "Pooled prototype terms"),
        ("paired", "Sum of products"),
        ("minimum", "Minimum"),
        ("transfer", "Added affine terms"),
    ]:
        keys = [k for k in ORDER if RESULTS[k].rule == key]
        if key == "transfer":
            yield r"\midrule"
        note = {
            "paired": " (response times coefficient)",
            "minimum": " (gated literal truths)",
        }.get(key, "")
        yield row(label, names(keys) + note, len(keys))


def maps():
    for label, modes in [
        ("Direct", ["direct"]),
        ("Conditional", ["conditional"]),
        ("Not established", ["unknown", "counterexample"]),
    ]:
        keys = [k for k in ORDER if RESULTS[k].score_from_map in modes]
        notes = {
            "spatial-max": " (maximum)",
            "spatial-last": " (last token)",
            "spatial-sum": " (sum under conservation)",
        }
        yield row(
            label,
            len(keys),
            names(
                keys,
                {k: notes.get(KEY.get(SPECS[k].operation("alpha")), "") for k in keys},
            ),
        )


def blocks():
    for mode in ("direct", "conditional"):
        keys = [k for k in ORDER if RESULTS[k].block_map == mode]
        yield row(mode.capitalize(), len(keys), names(keys))
    yield r"\midrule"
    for added in (False, True):
        keys = [
            k
            for k in ORDER
            if RESULTS[k].map_construction
            and (SPECS[k].operation("ell") is None) == added
        ]
        labels = {
            "fixed-scale-norm": " (fixed scale)",
            "channel-field": " (channel activations)",
            "cell-similarities": " (cell similarities)",
        }
        yield row(
            "New map" if added else "Alternative map",
            len(keys),
            names(keys, {k: labels[RESULTS[k].map_construction] for k in keys}),
        )


def tables():
    for code in FAMILIES:
        specs = [SPECS[k] for k in ORDER if family(SPECS[k]) == code]
        yield "components-" + code, "\n".join(row(*cells(s)) for s in specs)
        yield (
            "checks-" + code,
            "\n".join(
                row(ref(s.key), *map(mark, marks(RESULTS[s.key]).values()))
                for s in specs
            ),
        )
    ice = cells(SPECS["ice"])
    yield "example-ice", row(*(ice[i] for i in [0, 1, 5, 7, 8, 9, 10, 11]))
    for name, make in [
        ("coverage", coverage),
        ("guarantees", guarantee_table),
        ("architecture", architecture),
        ("patterns", grouped_recovery),
        ("transfer", transfer),
        ("native-scores", maps),
        ("block-maps", blocks),
    ]:
        yield name, "\n".join(make())
    before, after = totals()["recovery"]
    conditional = after + sum(a.conditional_rule is not None for a in RESULTS.values())
    yield (
        "transfer-chart",
        (HERE / "chart.tex")
        .read_text()
        .format_map(
            dict(
                before=before,
                after=after,
                conditional=conditional,
                total=len(SPECS),
                right=len(SPECS) + 1.4,
                added=after - before,
                extra=conditional - after,
                mid=(before + after) / 2,
                midextra=(after + conditional) / 2,
            )
        )
        .strip(),
    )


def patterns():
    """Group by actual construction, existing or added terms, and recovery bounds."""

    groups = {}
    for key in ORDER:
        spec, a = SPECS[key], RESULTS[key]
        if not (a.induced or a.rule == "transfer" or a.conditional_rule is Rule.AFFINE):
            continue
        # A pooled prototype head also has a second cut on the pooled responses.
        for alternate in (
            [False, True]
            if a.alternative == "pooled"
            else [a.conditional_rule is not None]
        ):
            added = not a.recovery
            head = Symbol("affine-head") if alternate else symbol(spec.entries("g")[0])
            decoder = symbol(spec.entries("D")[0], spec, "D")
            phi = Symbol("class-term") if added else symbol(spec.entries("phi")[0])
            rho = Symbol("recovery-sum") if added else symbol(spec.entries("rho")[0])
            extra = alternate and not a.exact_state
            group = (extra, head, decoder, phi, rho, added, a.exact_state)
            primary, secondary = groups.setdefault(group, ([], []))
            if alternate:
                detail = a.alternative.replace("-", " ")
                secondary.append(
                    ref(key) + r"$^{*}$" + (" (" + detail + ")" if detail else "")
                )
            else:
                primary.append(ref(key))
    return groups


def grouped_recovery():
    section = False

    def order(group):
        extra, g, d, phi, rho, added, state = group
        return (
            extra,
            d.key != "identity-decoder",
            g.key != "affine-head",
            added,
            g.key,
            d.key,
            phi.key,
        )

    for group, (base, alt) in sorted(
        patterns().items(), key=lambda item: order(item[0])
    ):
        extra, g, d, phi, rho, added, state = group
        if extra and not section:
            yield r"\midrule"
            yield r"\multicolumn{10}{@{}l}{\emph{Additional patterns under an affine head}}\\"
            section = True
        label = r"\newline ".join(", ".join(items) for items in (base, alt) if items)
        errors = (
            [0] * 4
            if state
            else [r"$\geq0$", r"$\leq L_g\recerror$", r"$\fiderror$", 0]
        )
        suffix = r"$^+$" if added else ""
        yield row(
            label,
            len(base) + len(alt),
            entry(g),
            entry(d),
            entry(phi) + suffix,
            entry(rho) + suffix,
            *errors,
        )
