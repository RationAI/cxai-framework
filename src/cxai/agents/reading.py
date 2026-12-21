"""Turn observations or peak locations into per-concept descriptions."""

import re
from collections.abc import Callable

from .rules import number

Call = Callable[[str, tuple[str, ...]], str]

READ = (
    "Complete 'is most relevant' with a location phrase beginning with at or on. "
    "Use only the supplied peak locations. Omit the name, score and direction of effect."
)


def read(
    name: str,
    presence: float,
    peaks: str,
    call: Call | None = None,
    *,
    centered=False,
):
    """The modality adapter extracts the peaks from the input and its relevance map."""
    if not 0 <= presence <= 1:
        raise ValueError("Expected a presence in [0,1]")
    inputs = (
        f"Name: {name}",
        f"Presence: {number(presence)}"
        + (" (0.5 is the training mean)" if centered else ""),
        f"Relevance peak: {peaks}",
    )
    reply = call(READ, inputs) if call and peaks != "no location stands out" else None
    detail = (
        ("is most relevant " + reply.strip().rstrip("."))
        if reply and reply.strip() and reply.strip().lower().rstrip(".") != "unclear"
        else ""
    )
    if not detail:
        if peaks == "no location stands out" or (
            reply and reply.strip().lower().rstrip(".") == "unclear"
        ):
            detail = "has no distinct relevance peak"
        elif peaks == "multiple locations":
            detail = "has equally high relevance at multiple locations"
        elif peaks.startswith("“"):
            detail = f"is most relevant at {peaks}"
        elif peaks in ("left", "right"):
            detail = f"is most relevant on the {peaks}"
        else:
            detail = "is most relevant at the " + peaks
    # Relevance can peak even for an absent concept.
    name_phrase = f"the concept “{name}”"
    if centered:
        relative = "below" if presence < 0.5 else "above" if presence > 0.5 else "at"
        name_phrase = (
            f"the {relative}-average response to “{name}”"
            if relative != "at"
            else f"the average response to “{name}”"
        )
    status = "has zero presence but " if presence == 0 else ""
    description = f"{name_phrase} {status}{detail}"
    return dict(
        name=name,
        inputs=list(inputs),
        question=READ if reply is not None else None,
        reply=reply,
        description=description,
    )


def _where_clause(name: str, observation: str) -> str:
    """Accept a single short observation. Keep raw replies in the evidence trace."""
    clause = observation.strip().strip('“”". ')
    match = re.fullmatch(r"where ([^.!?;:\n]+)", clause, flags=re.IGNORECASE)
    if not match or len(clause.split()) > 12:
        return ""
    subject = match[1].casefold()
    if len(subject.split()) < 2 or "unclear" in subject or "where" in subject.split():
        return ""
    # Text quotations are checked against the signal in observe_relevance.
    if subject.startswith("the phrase “") and subject.endswith("” ends"):
        return "where " + clause[6:]
    # Only quote a counted observation when its noun phrase agrees with
    # the label. The count comes exclusively from the observer, never the map.
    counted = re.fullmatch(
        r"(?:[1-9]\d*|one|two|three|four|five|six|seven|eight|nine|ten) (.+?) appears?",
        subject,
    )
    label = name.strip().casefold()
    if not counted or not label or counted[1] not in {label, label + "s"}:
        return ""
    return "where " + clause[6:]


def describe(
    name: str,
    presence: float,
    peaks: str,
    observation: str,
    *,
    centered=False,
):
    """Attach the blind observation to the measured location without inferring presence."""
    reader = read(name, presence, peaks, centered=centered)
    reader["inputs"].append("Relevance observation: " + observation)
    clause = _where_clause(name, observation)
    description = reader["description"]
    description = description[:1].upper() + description[1:]
    if peaks != "no location stands out" and clause:
        description += f", {clause}."
    reader["description"] = description
    return reader


INTERPRET = (
    "Describe how the named concept appears in this input. Use the concept observation "
    "to interpret the name and the relevance observation to focus on what matters. "
    "The name alone is not evidence. Give a short noun phrase about the observed "
    "content, or unclear if the observations do not support the name. "
    "Do not give a score, explain a prediction or invent details. Use at most eight words."
)


def interpret(
    name: str,
    presence: float,
    concept_observation: str,
    relevance: float,
    relevance_observation: str,
    call: Call,
    *,
    centered: bool = False,
):
    """Text-only reader. No signal, class, attribution or model output is available."""
    if not (0 <= presence <= 1 and 0 <= relevance <= 1):
        raise ValueError("Presence and relevance must lie in [0,1]")
    inputs = (
        f"Name: {name}",
        f"Presence: {presence:.4g}"
        + (" (0.5 is the training mean)" if centered else ""),
        f"Concept observation: {concept_observation}",
        f"Relevance: {relevance:.4g}",
        f"Relevance observation: {relevance_observation}",
    )
    reply = call(INTERPRET, inputs)
    phrase = reply.strip().strip('“”". ')
    term = f"the concept “{name}”"
    if centered:
        level = (
            "below-average"
            if presence < 0.5
            else "above-average"
            if presence > 0.5
            else "average"
        )
        term = f"the {level} response to “{name}”"
    elif presence == 0:
        term = f"the reported absence of “{name}”"
    if not phrase or phrase.lower() == "unclear":
        term += " has no clear match in the highlighted evidence"
    elif phrase.casefold() != name.casefold():
        term += f" is associated with “{phrase}”"
    else:
        term += f" has a reported presence of {number(presence)}"
    return dict(
        name=name,
        inputs=list(inputs),
        question=INTERPRET,
        reply=reply,
        description=term,
    )
