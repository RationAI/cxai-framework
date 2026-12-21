"""Compose concept-based explanations from fitted components."""

from .evaluation import attribution_recovery_error, completeness, evaluate, guarantees
from .explanation import Explanation, explain
from .framework import (
    Attribution,
    ConceptAutoencoder,
    ConceptExtractor,
    Decomposition,
    Localization,
)
from .integrations import decompose, token_model
from .realization import Realization

__all__ = [
    "Realization",
    "Attribution",
    "ConceptAutoencoder",
    "ConceptExtractor",
    "Decomposition",
    "Localization",
    "decompose",
    "token_model",
    "Explanation",
    "explain",
    "guarantees",
    "attribution_recovery_error",
    "completeness",
    "evaluate",
]
