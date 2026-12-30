"""Compose concept-based explanations from fitted components."""

from .components.definitions import Parameter
from .evaluation import (
    attribution_recovery_error,
    completeness,
    evaluate,
    heldout_recovery,
    localization_errors,
)
from .evaluation.guarantees import guarantees
from .explanation import Explanation, explain
from .fitting import Scope, fit, load_fit, save_fit
from .framework import Decomposition, Method, Realization
from .integrations import decompose, token_model
from .review import (
    applicable_extensions,
    applicable_modifications,
    compare,
    specification,
)

__all__ = [
    "heldout_recovery",
    "localization_errors",
    "Scope",
    "fit",
    "save_fit",
    "load_fit",
    "applicable_extensions",
    "applicable_modifications",
    "compare",
    "specification",
    "Method",
    "Realization",
    "Parameter",
    "Decomposition",
    "decompose",
    "token_model",
    "Explanation",
    "explain",
    "guarantees",
    "attribution_recovery_error",
    "completeness",
    "evaluate",
]
