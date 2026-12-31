"""LaTeX tables from the exported records. No model or framework imports."""

from .analysis import HERE, coverage, has, native, totals

SPACE_TEX = {
    "I": r"$[0,1]$",
    "simplex": r"$\Delta^{m-1}$",
    "W": r"$\mathcal V$",
    "R": r"$\mathbb R$",
    "R2m": r"$\mathbb R^{2m}$",
    "B": r"$B$",
    "N": r"$\mathbb R_+$",
    "R2": r"$\mathbb R^2$",
    "NG": r"$\mathbb R_+^G$",
    "IG": r"$[0,1]^G$",
    "RG": r"$\mathbb R^G$",
    "HiG": r"$H_i^G$",
    "bit": r"$\{0,1\}$",
    "Hi": r"$H_i$",
    "BiG": r"$B_i^G$",
    "VECG": r"$\mathrm{VEC}^G$",
    "NONG": r"$\mathrm{NON}^G$",
}


def marks(r):
    """Translate results into the marks used in Appendix D."""

    def mark(established):
        return "y" if established else "-"

    transfer = r["rule"] == "transfer"
    lower = "T" if transfer else mark(has(r, "Phi rho"))
    exact = "T" if transfer else mark(r["induced"] == "guaranteed")
    affine = mark(r["affine_head"] and r["affine_decoder"])
    if r["condition"]:
        exact = {"conservative": "S", "affine-head": "H"}.get(r["condition"], "A")
    if r["alternative"]:
        affine = "A"
    elif r["condition"] == "affine-head":
        affine = "H"
    if r["rule"] == "residual":
        exact = "-r"
    suffix = "*" if native(r, "sigma") else ""
    leakage = {"-": "-", "y": "B", "=": "B_0", "0": "B_0"}[r["presence"]]
    return dict(
        fidelity=mark((r["D"] != "-")),
        exactState=mark(r["reconstruction"] == "guaranteed"),
        lipschitz=r["lipschitz"],
        affineResidual=mark((r["D"] != "-") and r["affine_head"]),
        lower=lower,
        upper=lower if (r["D"] != "-") else "-",
        exactScore=exact,
        affineRule=affine,
        presence=r["presence"] + suffix,
        leakage=leakage + suffix,
    )


FAMILIES = ("AS", "AU", "PS", "PU")
NAMES = [
    "Supervised ante-hoc",
    "Unsupervised ante-hoc",
    "Supervised post-hoc",
    "Unsupervised post-hoc",
]
DASH = r"\textemdash"
GRID_CODES = {"AFFG", "CPG", "NMFG", "SUBG", "COMPG", "SAEG", "GROUPG"}


def ref(rows, key):
    return r"\instantiationref{%s}{%s}" % (key, rows[key]["method"])


def row(*cells):
    return " & ".join(map(str, cells)) + r"\\"


def entry(code):
    if code == "-":
        return DASH
    bare = code.rstrip("~")
    grid = bare in GRID_CODES
    flags = "G" * grid + r"\ddagger" * code.endswith("~")
    text = bare[:-1] if grid else bare
    return text + (r"$^{%s}$" % flags if flags else "")


def cells(r):
    def group(*slots):
        values = [entry(code) for slot in slots for code in r[slot].split("/")]
        return ", ".join(values) if any(v != DASH for v in values) else DASH

    def space(name):
        return SPACE_TEX.get(r[name], r[name])

    return [
        r"\hypertarget{inst-%s}{}%s~\citep{%s}" % (r["key"], r["method"], r["bibkey"]),
        space("X"),
        space("Y"),
        space("Z"),
        group("h"),
        group("g"),
        space("Vi"),
        group("Ei", "sigma"),
        group("D"),
        group("r"),
        group("Phi", "rho", "tau"),
        group("ell", "alpha"),
        group("ellAttr", "alphaAttr"),
    ]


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


def coverage_table(rows):
    fields = coverage(rows)
    groups = [[s for s in rows.values() if s["family"] == f] for f in FAMILIES]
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
        ("Decoder $D$", "D"),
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
        counts = [fields[field][family] for family in FAMILIES]
        yield row(
            label,
            *(r"\profilecell{%d}{%d}" % (n, len(g)) for n, g in zip(counts, groups)),
            sum(counts),
        )


def guarantee_table(rows):
    counts = totals(rows)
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


def names(rows, keys, notes=None):
    return ", ".join(ref(rows, k) + (notes or {}).get(k, "") for k in keys)


def architecture(rows):
    for code, label in [*zip(FAMILIES, NAMES), (None, "All methods")]:
        group = [r for r in rows.values() if code is None or r["family"] == code]
        selected = [r["key"] for r in group if r["Phi"] != "-"]
        yield row(
            label if code else r"\midrule " + label,
            sum(r["D"] == "ID" for r in group),
            sum(r["affine_head"] for r in group),
            sum(r["affine_decoder"] for r in group),
            sum(r["affine_head"] and r["affine_decoder"] for r in group),
            names(rows, selected) if code else f"{len(selected)} methods",
        )


def component_rows(rows):
    for code, label in zip(FAMILIES, NAMES):
        yield r"\multicolumn{13}{@{}l}{\textbf{%s}}\\" % label
        for r in rows.values():
            if r["family"] == code:
                yield row(*cells(r))
        yield r"\addlinespace[2pt]"


def check_rows(rows):
    for code, label in zip(FAMILIES, NAMES):
        yield r"\multicolumn{12}{@{}l}{\textbf{%s}}\\" % label
        for k, r in rows.items():
            if r["family"] != code:
                continue
            checks = list(marks(r).values())
            original = (
                "y"
                if r["original"] == "guaranteed"
                else (
                    "T"
                    if r["rule"] == "transfer" and r["reconstruction"] == "guaranteed"
                    else "-"
                )
            )
            checks.insert(7, original)
            yield row(ref(rows, k), *map(mark, checks))
        yield r"\addlinespace[2pt]"


def conditions(rows):
    for condition in sorted({r["condition"] for r in rows.values()} - {""}):
        keys = [key for key, r in rows.items() if r["condition"] == condition]
        yield row(names(rows, keys), rows[keys[0]]["reason"])


def transfer(rows):
    for key, label in [
        ("affine", "Affine block terms"),
        ("factored", "Composition"),
        ("pooled", "Pooled prototype terms"),
        ("paired", "Sum of products"),
        ("minimum", "Minimum"),
        ("transfer", "Added affine terms"),
    ]:
        keys = [k for k in rows if rows[k]["rule"] == key]
        if not keys:
            continue
        if key == "transfer":
            yield r"\midrule"
        note = {
            "paired": " (response times coefficient)",
            "minimum": " (gated literal truths)",
        }.get(key, "")
        yield row(label, names(rows, keys) + note, len(keys))


def maps(rows):
    for label, modes in [
        ("Direct", ["direct"]),
        ("Conditional", ["conditional"]),
        ("Not established", ["unknown"]),
        ("Counterexample", ["counterexample"]),
    ]:
        keys = [k for k in rows if rows[k]["score_from_map"] in modes]
        notes = {
            "MAX": " (maximum)",
            "LAST": " (last token)",
            "SUM": " (sum under conservation)",
        }
        yield row(
            label,
            len(keys),
            names(
                rows,
                keys,
                {k: notes.get(rows[k]["alpha"].rstrip("~"), "") for k in keys},
            ),
        )


def blocks(rows):
    for mode in ("direct", "conditional", "unknown"):
        keys = [k for k in rows if rows[k]["block_map"] == mode]
        yield row(
            "Not established" if mode == "unknown" else mode.capitalize(),
            len(keys),
            names(rows, keys),
        )
    yield r"\midrule"
    for added in (False, True):
        keys = [
            k
            for k in rows
            if rows[k]["map_construction"] and (rows[k]["ell"] == "-") == added
        ]
        labels = {
            "fixed-scale-norm": " (fixed scale)",
            "channel-field": " (channel activations)",
            "cell-similarities": " (cell similarities)",
        }
        yield row(
            "New map" if added else "Alternative map",
            len(keys),
            names(rows, keys, {k: labels[rows[k]["map_construction"]] for k in keys}),
        )


def tables(rows):
    for name, make in [
        ("components", component_rows),
        ("checks", check_rows),
        ("conditions", conditions),
        ("coverage", coverage_table),
        ("guarantees", guarantee_table),
        ("architecture", architecture),
        ("patterns", grouped_recovery),
        ("transfer", transfer),
        ("native-scores", maps),
        ("block-maps", blocks),
    ]:
        yield name, "\n".join(make(rows))


def patterns(rows):
    """Group each certified method once at the reviewed layer and output."""
    groups = {}
    for key, r in rows.items():
        added = r["rule"] == "transfer"
        if not added and r["induced"] != "guaranteed":
            continue
        signature = (
            r["g"],
            r["D"],
            "TERM" if added else r["Phi"],
            "RS" if added else r["rho"],
            added,
            r["reconstruction"] == "guaranteed",
        )
        groups.setdefault(signature, []).append(key)
    return groups


def grouped_recovery(rows):
    for (g, d, phi, rho, added, state), keys in sorted(patterns(rows).items()):
        # With exact induced recovery, ARE_f equals FE irrespective of reconstruction.
        errors = (
            [0] * 4
            if state
            else [r"$\geq0$", r"$\leq L_g\recerror$", r"$\fiderror$", 0]
        )
        suffix = r"$^+$" if added else ""
        yield row(
            names(rows, keys),
            len(keys),
            entry(g),
            entry(d),
            entry(phi) + suffix,
            entry(rho) + suffix,
            *errors,
        )
