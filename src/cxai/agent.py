"""One protocol for localized or named concepts and scalar or vector scores."""

from collections.abc import Callable
from dataclasses import dataclass
from math import fsum, isfinite
from typing import Literal

READ = (
    "Return one phrase only: concept name, all listed locations, signed contribution "
    "or rule value for each target. Omit relevance weights."
)
WRITE = (
    "Explain the notes in at most 45 words. Give one short clause per concept "
    "with its name, locations and signed values. Finish with the result using the rule. "
    "No headings or speculation."
)


@dataclass(frozen=True)
class ConceptEvidence:
    """One named concept with one value per target, in target order."""

    name: str
    values: tuple[float, ...]
    location: str = ""


@dataclass(frozen=True)
class Evidence:
    """The score reconstruction available to the agent, without a model or prediction.

    A numeric reference specifies a sum with a shared starting value. None
    specifies a minimum over concept values. Decision metadata describes
    the score scale and never includes the observed decision.
    """

    concepts: tuple[ConceptEvidence, ...]
    targets: tuple[str, ...]
    reference: float | None = 0.0
    decision: Literal["scores", "highest", "sign"] = "scores"
    signs: tuple[str, str] | None = None

    def __post_init__(self):
        if not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError("Provide distinct score targets")
        if self.reference is not None and not isfinite(self.reference):
            raise ValueError("The reference must be finite")
        for concept in self.concepts:
            if len(concept.values) != len(self.targets) or not all(
                map(isfinite, concept.values)
            ):
                raise ValueError("Each concept needs one finite value per target")
        if self.decision == "sign":
            if len(self.targets) != 1 or not self.signs or len(self.signs) != 2:
                raise ValueError("Sign decisions need one score and two labels")
        elif self.decision not in ("scores", "highest") or self.signs is not None:
            raise ValueError("Invalid decision rule")

    def rule(self) -> str:
        rule = (
            "Take the minimum rule value."
            if self.reference is None
            else f"Add contributions to the starting value {self.reference:.3f} for each score."
        )
        if self.signs:
            positive, negative = self.signs
            return rule + f" Positive favors {positive}. Negative favors {negative}."
        if self.decision == "highest":
            return rule + " The higher score wins. Equal scores are a tie."
        return rule


def explain(
    source: Evidence, call: Callable[[str, tuple[str, ...]], str]
) -> dict | None:
    """Use only the concept outputs and recovery rule. Never pass the model score."""
    minimum = source.reference is None
    if not source.concepts:
        return None
    readers = []
    for c in source.concepts:
        values = ", ".join(
            f"{target} {v:+.3f}"
            for target, v in zip(source.targets, c.values, strict=True)
        )
        inputs = (
            f"Concept: {c.name}.",
            c.location or "Location: not supplied.",
            ("Rule value: " if minimum else "Contribution: ") + values + ".",
        )
        readers.append(
            dict(
                name=c.name, inputs=list(inputs), question=READ, raw=call(READ, inputs)
            )
        )
    totals = [
        min(vs) if minimum else fsum((source.reference, *vs))
        for vs in zip(*(c.values for c in source.concepts), strict=True)
    ]
    accounting = (
        "Explanation result: "
        + ", ".join(
            f"{t} {v:+.3f}" for t, v in zip(source.targets, totals, strict=True)
        )
        + "."
    )
    inputs = (source.rule(), *(r["raw"] for r in readers), accounting)
    writer = dict(inputs=list(inputs), question=WRITE, raw=call(WRITE, inputs))
    return dict(readers=readers, writer=writer, totals=totals)
