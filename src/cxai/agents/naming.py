"""Build a concept catalogue from supplied names or contrasting reference groups."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Reference:
    """One scored, localized reference. Index is its position in the fixed sample."""

    index: int
    score: float
    signal: object
    localization: object


Group = tuple[Reference, ...]


@dataclass(frozen=True)
class ConceptName:
    name: str
    source: str = "supplied"
    high: Group = ()
    low: Group = ()
    prompt: str = ""


def contrast(references: Sequence[Reference], size: int) -> tuple[Group, Group]:
    """Stable top and bottom groups for the chosen criterion."""
    if size < 1 or 2 * size > len(references):
        raise ValueError("Provide two disjoint reference groups")
    if any(not 0 <= r.score <= 1 for r in references):
        raise ValueError("Expected bounded reference scores")
    if len({r.index for r in references}) != len(references):
        raise ValueError("Reference indices must be distinct")
    ranked = sorted(references, key=lambda r: (-r.score, r.index))
    high, low = tuple(ranked[:size]), tuple(ranked[-size:])
    return high, low


def name_concept(
    references: Sequence[Reference],
    namer: Callable[[str, Group, Group], str],
    *,
    mode: str = "presence",
    size: int = 3,
    instruction: str | None = None,
) -> ConceptName:
    """Build one catalogue record, independently of any input being explained."""
    if mode not in ("presence", "relevance"):
        raise ValueError("Choose presence or relevance for this realization")
    high, low = contrast(references, size)
    prompt = instruction or (
        f"The first group ranks highest by {mode} and the second lowest. "
        "Name the pattern shared by the highlighted regions of the first group. "
        "Use the second group for contrast. Return one short noun phrase, "
        "or unclear if no consistent pattern is evident."
    )
    name = "unclear"
    if high[0].score != low[-1].score:
        name = namer(prompt, high, low).strip() or name
    return ConceptName(name, mode, high, low, prompt)


def catalogue(
    concepts: Sequence[str | Sequence[Reference]],
    namer: Callable[[str, Group, Group], str] | None = None,
    *,
    mode: str = "presence",
    size: int = 3,
    instruction: str | None = None,
) -> tuple[ConceptName, ...]:
    """Build once per realization. Supply a name or scored examples per index."""
    records = []
    for item in concepts:
        if isinstance(item, str):
            if not item.strip():
                raise ValueError("Supply a nonempty name or naming evidence")
            records.append(ConceptName(item))
        else:
            if namer is None:
                raise ValueError("A namer is required for unnamed concepts")
            records.append(
                name_concept(item, namer, mode=mode, size=size, instruction=instruction)
            )
    return tuple(records)
