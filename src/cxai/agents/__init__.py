"""End-user explanations built on top of CXAI realizations."""

from .exemplars import name_concepts
from .located import explain_localized, observe_where, read_observation
from .location import peak_location
from .naming import ConceptName, Reference, catalogue, contrast, name_concept
from .observation import localized, observe, observe_pair
from .reading import Call, describe, interpret, read
from .reporting import report
from .rules import Rule
from .selection import select
from .system import explain, observe_and_describe, observe_and_read
from .verbalization import verbalize
from .writing import write

__all__ = [
    "Call",
    "Rule",
    "Reference",
    "ConceptName",
    "catalogue",
    "contrast",
    "name_concept",
    "name_concepts",
    "select",
    "peak_location",
    "explain_localized",
    "observe_where",
    "read_observation",
    "localized",
    "observe",
    "observe_pair",
    "interpret",
    "read",
    "describe",
    "observe_and_describe",
    "observe_and_read",
    "write",
    "report",
    "explain",
    "verbalize",
]
