"""Semantic spaces declared by method classes, independent of tensor layout."""

from dataclasses import dataclass
from enum import Enum, auto


class Space(Enum):
    """What a value represents, independently of its storage type."""

    IMAGE = auto()
    MASKED_IMAGE = auto()
    GRAPH = auto()
    TEXT = auto()
    WITH_CONTEXT = auto()
    NONNEGATIVE_VECTOR = auto()
    VECTOR = auto()
    CONCEPTS = auto()
    LOGIT = auto()
    CENTERED_LOGIT = auto()
    EVIDENCE = auto()
    DISTRIBUTION = auto()
    UNIT_INTERVAL = auto()
    EMBEDDING_AND_TRUTH = auto()
    SUBSPACE = auto()
    NONNEGATIVE = auto()
    REAL = auto()
    RESPONSE_AND_WEIGHT = auto()
    EMBEDDING_PAIR = auto()
    BINARY = auto()
    COEFFICIENT_GROUP = auto()


@dataclass(frozen=True)
class Field:
    """One value per position, such as a feature vector per cell or token."""

    value: Space
