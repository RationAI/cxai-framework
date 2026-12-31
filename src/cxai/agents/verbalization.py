"""Independent readers describe each component, then a writer combines their outputs."""

from bisect import bisect_left
from collections.abc import Sequence
from functools import partial
from math import fsum, isfinite
from sys import float_info

import torch

from .._cache import shared_computations
from ..components.localization import UndefinedLocalization
from ..components.model import ReferenceSum, reference_sum
from ..components.rules import relative
from .exemplars import ExemplarName, block_name
from .reading import Call

READER = (
    "In one short sentence state where the concept appears. Use the given name and "
    "all listed locations. If no location is given, just repeat the name. No speculation."
)
SYNTHESIS = (
    "Write one plain sentence under 20 words. Mention the concepts and their "
    "locations. No other claims."
)


def _map_claim(field, name, kind, positions):
    values = field.detach().double().abs()
    total = float(values.sum())
    if not total:
        return f"The {kind} for {name} is zero everywhere.", total
    if values.ndim == 2:
        # Partition pixel centres into disjoint thirds, even for uneven grids.
        h, w = values.shape
        rows = (torch.arange(h) + 0.5).mul(3 / h).long()
        cols = (torch.arange(w) + 0.5).mul(3 / w).long()
        mass = torch.bincount(
            (3 * rows[:, None] + cols).flatten(), values.flatten(), minlength=9
        )
        locations = (
            "top left",
            "top center",
            "top right",
            "middle left",
            "center",
            "middle right",
            "bottom left",
            "bottom center",
            "bottom right",
        )
    else:
        mass = values.flatten()
        locations = (
            positions
            if positions is not None
            else [f"position {i}" for i in range(len(mass))]
        )
        if len(locations) != len(mass):
            raise ValueError("positions must follow the spatial order of the map")
    peaks = torch.isclose(mass, mass.max(), atol=0, rtol=1e-6).nonzero().flatten()
    if len(peaks) == len(mass) and len(mass) > 1:
        where = "uniform across locations"
    elif len(peaks) > 3:
        where = f"tied across {len(peaks)} locations"
    else:
        where = " and ".join(locations[i] for i in peaks.tolist())
    return f"Strongest spatial evidence: {where}.", total


DEFAULT_COVERAGE = 0.95
RELATIVE = "Relative magnitude"


def additive_reference(method):
    """Recognize the catalogue sum without evaluating any model or recovery."""
    rho = method.rho
    if isinstance(rho, ReferenceSum):
        return float(rho.reference)
    if rho is reference_sum:
        return 0.0
    if isinstance(rho, partial) and rho.func is reference_sum and not rho.args:
        return float(rho.keywords.get("reference", 0))
    return None


def evidence(
    report,
    names: Sequence[str | ExemplarName],
    target: str,
    *,
    additive_bias=None,
    positions=None,
):
    """Only concept evidence can cross the boundary to the language calls."""
    names = [
        block_name(i, name.label) if isinstance(name, ExemplarName) else name
        for i, name in enumerate(names)
    ]
    groups = {}
    for key, title, label in [
        ("c", "Presence", "presence"),
        ("native_scores", "Native activation", "native activation"),
        ("phi", "Attribution", "attribution"),
        ("r", "Relevance", "relevance"),
    ]:
        if key not in report:
            continue
        vector = torch.as_tensor(report[key], dtype=torch.float64)
        if vector.ndim != 1:  # structured attributions have no canonical scalar reading
            continue
        if vector.numel() != len(names) or not vector.isfinite().all():
            raise ValueError(f"{key} must supply one finite score per concept")
        facts = []
        for i, (name, value) in enumerate(zip(names, vector.tolist(), strict=True)):
            if key == "phi":
                sentence = f"{name} has a signed contribution of {value:+.4g}."
            else:
                sentence = f"The {label} score for {name} is {value:.5g}."
            facts.append(dict(text=sentence, value=value, concept=i))
        groups[title] = facts

    for key, title in [
        ("concept_maps", "Concept map"),
        ("attribution_maps", "Attribution map"),
        ("relevance_maps", "Relevance map"),
    ]:
        if key not in report:
            continue
        field = torch.as_tensor(report[key], dtype=torch.float64).cpu()
        if (
            field.ndim < 2
            or field.shape[-1] != len(names)
            or not field.isfinite().all()
        ):
            raise ValueError(
                "expected finite spatial fields with concepts on the last axis"
            )
        facts = []
        for i, name in enumerate(names):
            sentence, total = _map_claim(field[..., i], name, title.lower(), positions)
            facts.append(
                dict(text=sentence[0].upper() + sentence[1:], value=total, concept=i)
            )
        groups[title] = facts
    rule = None
    if additive_bias is not None and "Attribution" in groups:
        if not isfinite(additive_bias):
            raise ValueError("the additive reference must be finite")
        shares = relative(torch.as_tensor(report["phi"], dtype=torch.float64)).tolist()
        groups[RELATIVE] = [
            dict(
                text=f"{names[i]} accounts for {share:.2%} of absolute attribution.",
                value=share,
                concept=i,
            )
            for i, share in enumerate(shares)
        ]
        rule = (
            f"Rule: sum the signed contributions and add the reference {float(additive_bias):.5g}. "
            "Positive terms raise the score. Negative terms lower it."
        )
    source = dict(target=target, names=names, groups=groups, rule=rule)
    if rule:
        source["reference"] = float(additive_bias)
    return source


def _focus(groups, limit=2):
    """Use one ranking scale. Never mix detection and contribution magnitudes."""
    for key in (
        "Relevance",
        "Attribution",
        "Attribution map",
        "Relevance map",
        "Presence",
        "Native activation",
        "Concept map",
    ):
        if key in groups:
            ranked = sorted(groups[key], key=lambda f: -abs(f["value"]))
            chosen = [f["concept"] for f in ranked if f["value"] != 0][:limit]
            return key, chosen
    return None, []


def _heading(groups, i):
    if "Attribution" in groups:
        value = groups["Attribution"][i]["value"]
        if value > 0:
            return "Positive contribution"
        if value < 0:
            return "Negative contribution"
        return "Zero contribution"
    if "Relevance" in groups:
        return "Relevant concepts"
    if "Attribution map" in groups or "Relevance map" in groups:
        return "Localized evidence"
    return "Detection only"


def _selections(source, coverage=None):
    """Choose one prefix for live use, or all possible prefixes for offline replay."""
    groups = source["groups"]
    if RELATIVE not in groups:
        measure, concepts = _focus(groups)
        yield dict(measure=measure, concepts=concepts)
        return
    terms = [fact["value"] for fact in groups["Attribution"]]
    ranked = sorted((i for i, a in enumerate(terms) if a), key=lambda i: -abs(terms[i]))
    total = fsum(map(abs, terms))
    if not ranked:
        yield dict(measure=RELATIVE, concepts=[], retained=None, bound=0.0, error=0.0)
        return

    def retained(end):
        return fsum(abs(terms[i]) for i in ranked[:end]) / total

    sizes = range(1, len(ranked) + 1)
    if coverage is not None:
        # Keep tiny terms at 100% even when adding them does not change the
        # floating-point total. Ties in absolute magnitude follow block order.
        # Allow roundoff at the threshold, e.g. 2.999999999999999 out of 4.
        cutoff = coverage * (1 - 2 * float_info.epsilon)
        index = -1 if coverage == 1 else bisect_left(sizes, cutoff, key=retained)
        sizes = [sizes[index]]
    for end in sizes:
        kept = ranked[:end]
        omitted = [terms[i] for i in ranked[end:]]
        yield dict(
            measure=RELATIVE,
            concepts=kept,
            retained=retained(end),
            bound=fsum(map(abs, omitted)),
            error=abs(fsum(omitted)),
        )


def select_concepts(source, coverage=DEFAULT_COVERAGE):
    """Retain at least the requested share of absolute additive attribution.

    Other recoveries use the original two-concept heuristic. At full coverage
    keep every nonzero term, even if a tiny term rounds away in the total.
    """
    if isinstance(coverage, bool) or not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    return next(_selections(source, coverage))


def compose(source, agent: Call | None = None, *, coverage=DEFAULT_COVERAGE):
    """Call readers only for the selected concepts, then combine their observations."""
    return _describe(source, agent, select_concepts(source, coverage))


def coverage_traces(source, agent=None):
    """Precompute just the distinct selections for an offline coverage slider."""
    return [_describe(source, agent, focus) for focus in _selections(source)]


TERM_READER = (
    "In one sentence keep the exact concept name, number if given, amount, "
    "whether it raises or lowers the score and any peak location. "
    "Quoted names are tentative labels. Never claim an object is present."
)
TERM_WRITER = (
    "Write one short sentence about the score. Name each concept with its signed "
    "value in parentheses. Group increases and decreases. Keep concept numbers "
    "for ambiguous or repeated labels. Do not infer objects, a total or a prediction."
)


def _balance(source, chosen):
    """Compute signed totals from CXAI alone, before rounding any displayed term."""
    values = [f["value"] for f in source["groups"]["Attribution"]]
    terms = [values[i] for i in chosen]
    bias = source["reference"]
    positive = fsum(v for v in terms if v > 0)
    negative = fsum(v for v in terms if v < 0)
    omitted = fsum(v for i, v in enumerate(values) if i not in chosen)
    partial = fsum([bias, *terms])
    total = fsum([bias, *values])
    truncated = len(terms) < sum(bool(v) for v in values)
    if positive and negative:
        relation = (
            "outweigh"
            if positive > -negative
            else "fall short of"
            if positive < -negative
            else "cancel"
        )
        sentence = (
            f"Increases of {positive:.4g} {relation} decreases of {-negative:.4g}."
        )
    elif terms:
        sentence = f"The selected terms {'raise' if positive else 'lower'} the score by {abs(positive + negative):.4g}."
    else:
        sentence = "All attributions are zero."
    score = "subtotal" if truncated else "recovered score"
    sentence += f" With the reference ({bias:+.4g}), the {score} is {partial:.4g}."
    if truncated:
        sentence += f" Omitted terms add {omitted:+.4g}, giving {total:.4g} in full."
    return dict(
        positive=positive,
        negative=negative,
        reference=bias,
        omitted=omitted,
        selected=partial,
        total=total,
        text=sentence,
    )


def _numeric_trace(source, agent, focus):
    groups = source["groups"]
    chosen = focus["concepts"]
    balance = _balance(source, chosen)
    stages = []
    for i in chosen:
        name = source["names"][i]
        value = groups["Attribution"][i]["value"]
        direction = "raises" if value > 0 else "lowers"
        cue = next(
            (
                groups[key][i]["text"]
                for key in ("Attribution map", "Relevance map", "Concept map")
                if key in groups and groups[key][i]["value"]
            ),
            None,
        )
        term = f"{name} {direction} the score by {abs(value):.4g}."
        cues = [term] + ([cue] if cue else [])
        raw = agent(TERM_READER, tuple(cues)) if agent else " ".join(cues)
        stages.append(
            dict(title=name, concept=i, question=TERM_READER, inputs=cues, raw=raw)
        )
    sections = []
    if stages:
        inputs = [s["raw"] for s in stages]
        if agent and len(inputs) > 1:
            raw = agent(TERM_WRITER, tuple(inputs))
            sections.append(
                dict(
                    title="Agent interpretation",
                    question=TERM_WRITER,
                    inputs=inputs,
                    raw=raw,
                )
            )
        else:
            sections.append(
                dict(
                    title="Agent interpretation" if agent else "Selected evidence",
                    question=None,
                    inputs=inputs,
                    raw=" ".join(inputs),
                )
            )
    # Names and numerical terms are evidence. The generated narrative may
    # omit a concept or get its sign wrong, so keep the two independently visible.
    lines = [balance["text"]]
    if agent and chosen:
        lines.append(
            " · ".join(
                f"{source['names'][i]} ({groups['Attribution'][i]['value']:+.4g})"
                for i in chosen
            )
        )
    summary = "\n".join([*lines, *(s["raw"] for s in sections)])
    return dict(
        focus=focus, stages=stages, synthesis=sections, balance=balance, summary=summary
    )


def _describe(source, agent, focus):
    if "reference" in source:
        return _numeric_trace(source, agent, focus)

    groups = source["groups"]
    ranking, chosen = focus["measure"], focus["concepts"]
    stages = []
    by_heading = {}
    for i in chosen:
        name = source["names"][i]
        cues = [f"Concept: {name}."]
        for key in ("Attribution map", "Relevance map", "Concept map"):
            if key in groups and groups[key][i]["value"]:
                cues.append(groups[key][i]["text"])
                break
        raw = " ".join(cues) if agent is None else agent(READER, tuple(cues))
        stages.append(
            dict(title=name, concept=i, question=READER, inputs=cues, raw=raw)
        )
        by_heading.setdefault(_heading(groups, i), []).append(raw)

    # The writer combines observations within a direction. The CXAI computation
    # supplies the direction and value once per concept, even for disjoint peaks.
    sections = []
    for heading, inputs in by_heading.items():
        # A single observation is already a sentence. Only merge multiple observations.
        merge = agent is not None and len(inputs) > 1
        raw = agent(SYNTHESIS, tuple(inputs)) if merge else " ".join(inputs)
        sections.append(
            dict(
                title=heading,
                question=SYNTHESIS if merge else None,
                inputs=inputs,
                raw=raw,
            )
        )
    summary = "\n".join(f"{s['title']}: {s['raw']}" for s in sections)
    if not chosen:
        summary = (
            f"No nonzero {ranking.lower()} for this target."
            if ranking
            else "No concept measurements available for this target."
        )
    return dict(
        focus=focus,
        stages=stages,
        synthesis=sections,
        summary=summary,
    )


def verbalize(
    method,
    x,
    *,
    names,
    target,
    agent: Call | None = None,
    coverage=DEFAULT_COVERAGE,
    positions=None,
    additive_bias=None,
):
    """Explain one input and return the evidence, raw reader outputs and summary."""
    if len(names) != method.k:
        raise ValueError("provide a name for each concept")
    report = {}
    with shared_computations(method, x):
        if method.sigma is not None:
            report["c"] = method.presences(x)
        if method.sigma_native is not None:
            report["native_scores"] = method.native_scores(x)
        if method.phi is not None:
            report["phi"] = method.attributions(x)
        if method.has_relevance:
            report["r"] = method.relevances(x)
        for key, op, read in (
            ("concept_maps", method.ell, method.concept_localizations),
            ("attribution_maps", method.ell_attr, method.attribution_localization),
            ("relevance_maps", method.ell_rel, method.relevance_localization),
        ):
            if op is not None:
                try:
                    report[key] = read(x)
                except UndefinedLocalization:
                    continue
    reference = additive_reference(method)
    if additive_bias is not None and float(additive_bias) != reference:
        raise ValueError("additive_bias must match the configured reference sum")
    source = evidence(
        report, names, target, additive_bias=reference, positions=positions
    )
    return {"source": source, **compose(source, agent, coverage=coverage)}
