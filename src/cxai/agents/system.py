"""Compose agent stages independently of the model, dataset and CXAI method."""

from collections.abc import Callable, Sequence

from .location import peak_location
from .observation import observe_pair, observe_relevance
from .reading import Call, describe, interpret
from .rules import Rule, Scores
from .selection import select
from .writing import write


def observe_and_describe(
    name: str,
    presence: float,
    signal,
    relevance_map,
    *,
    vision: Callable[[str, str], str],
    language: Call,
    centered: bool = False,
    context: bool = False,
):
    """Observe relevance alone, then attach the name and peaks without an LM call."""
    peaks = peak_location(
        relevance_map, tokens=signal if isinstance(signal, list) else None
    )
    view = observe_relevance(signal, relevance_map, vision, language, context=context)
    reader = describe(
        name,
        presence,
        peaks,
        view["observation"],
        centered=centered,
    )
    return dict(reader, relevance_view=view)


def observe_and_read(
    name: str,
    presence: float,
    relevance: float,
    signal,
    concept_map,
    relevance_map,
    *,
    vision: Callable[[str, str], str],
    language: Call,
    centered: bool = False,
):
    """Keep the original signal out of the reader and the name out of the observer."""
    concept, relevant = observe_pair(
        signal, concept_map, relevance_map, vision, language
    )
    reader = interpret(
        name,
        presence,
        concept["observation"],
        relevance,
        relevant["observation"],
        language,
        centered=centered,
    )
    return dict(reader, concept_view=concept, relevance_view=relevant)


def explain(
    rule: Rule,
    relevance: Sequence[float],
    attributions: Sequence[Scores],
    reader: Callable[[int], dict],
    *,
    threshold=0.0,
    subject_word="It",
):
    """Evaluate only the selected readers. A trace records the input to each stage."""
    if len(relevance) != len(attributions):
        raise ValueError("Each concept needs one attribution and one relevance")
    if rule.bias is None:
        if len(rule.targets) != 1 or not attributions:
            raise ValueError("The minimum writer explains one nonempty class rule")
        truths = [v for (v,) in attributions]
        if any(not 0 <= t <= 1 for t in truths):
            raise ValueError("Gated truths must be in [0,1]")
        minimum = min(truths)
        if any(r != (t == minimum) for r, t in zip(relevance, truths, strict=True)):
            raise ValueError(
                "The minimum writer requires relevance marking all minimizers"
            )
    selected = select(relevance, threshold)
    # Serialize traces by concept ID. Only the writer chooses the prose order.
    indices = sorted(selected)
    readers = [dict(reader(i), index=i) for i in indices]
    terms = {p["index"]: (p["description"], attributions[p["index"]]) for p in readers}
    return dict(
        relevance=list(relevance),
        selected=indices,
        readers=readers,
        writer=write(rule, terms, subject_word=subject_word),
    )
