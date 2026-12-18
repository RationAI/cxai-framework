"""Explain an additive score using only localized concept evidence."""

from math import fsum

from cxai.verbalization import evidence, select_concepts

CORNERS = ("top left", "top right", "bottom left", "bottom right")
READ = (
    "Report only this one concept as a short phrase in this exact format: "
    "name at location(s) (signed contribution). Include all locations. "
    "There is one contribution for the whole concept."
)
WRITE = (
    "Explain the reader notes in order. The strongest effect comes first. "
    "For each concept write one sentence: The [color and shape] at [all locations] "
    "supports [Yes or No] ([signed value]). Positive supports Yes, negative supports No. "
    "End with one sentence giving the total and which answer the combined evidence "
    "supports. Avoid other claims."
)
SINGLE = (
    "Write one simple sentence using this pattern: The [color and shape] at "
    "[all locations] contributes [signed value], favoring [Yes or No]. "
    "Keep the word pair when given. Positive favors Yes, negative favors No. "
    "Do not repeat the locations or infer the final prediction."
)


def description(raw, count):
    label = raw.strip(" .\n").replace(",", "").lower()
    if count == 2:
        # The visual model sometimes puts the shape before the two colors.
        words = label.split()
        if len(words) == 3 and words[0] == "triangle":
            shape, first, second = words
            label = f"{first}-{second} {shape}"
        return label.capitalize() + " pair"
    return label.capitalize()


def spatial_evidence(axes, values, support, bias):
    """Split each concept's relative magnitude uniformly over its detected tiles."""
    if bias is None or support.shape != (len(values), 2, 2):
        raise ValueError("Expected additive recovery and one 2 by 2 mask per term")
    keys = list(map(str, axes))
    source = evidence({"phi": values}, keys, "Yes", additive_bias=bias)
    focus = select_concepts(source, coverage=1)
    terms = []
    for i in focus["concepts"]:
        mask = support[i]
        if not mask.sum():
            raise ValueError("A contributing concept needs spatial evidence")
        relative = source["groups"][focus["measure"]][i]["value"]
        terms.append(
            dict(
                key=keys[i],
                value=float(values[i]),
                mask=(mask.double() / mask.sum() * relative).tolist(),
            )
        )
    return dict(terms=terms, bias=float(bias), rule=source["rule"], size=len(values))


def compose_spatial(case, names, call, *, limit=None, writer_prompt=None):
    """Calls are isolated. Only the reader outputs, rule and arithmetic reach the writer."""
    terms = case["terms"]
    selected = terms[:limit]
    if not selected:
        raise ValueError("Select at least one nonzero attribution")
    readers = []
    for term in selected:
        mask = [v for row in term["mask"] for v in row]
        positions = [pos for pos, v in zip(CORNERS, mask, strict=True) if v]
        name = description(names[term["key"]], len(positions))
        inputs = (
            f"Concept: {name}.",
            "Relevance by tile: "
            + ", ".join(
                f"{pos} {value:.3f}"
                for pos, value in zip(CORNERS, mask, strict=True)
                if value
            )
            + ". All other tiles have zero relevance.",
            f"Signed contribution: {term['value']:+.3f}.",
        )
        readers.append(
            dict(inputs=list(inputs), name=name, question=READ, raw=call(READ, inputs))
        )
    total = fsum([case["bias"], *(t["value"] for t in selected)])
    share = fsum(abs(t["value"]) for t in selected) / fsum(
        abs(t["value"]) for t in terms
    )
    accounting = (
        f"Explanation total {total:+.3f}."
        if len(selected) == len(terms)
        else f"Partial evidence only. Subtotal {total:+.3f}."
    )
    inputs = (case["rule"], *(r["raw"] for r in readers), accounting)
    prompt = writer_prompt or (SINGLE if len(readers) == 1 else WRITE)
    writer = dict(inputs=list(inputs), question=prompt, raw=call(prompt, inputs))
    return dict(readers=readers, writer=writer, share=share, total=total)
