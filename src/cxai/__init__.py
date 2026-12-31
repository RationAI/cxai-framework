"""Compose concept-based explanations from fitted components."""

from .components.definitions import Parameter
from .evaluation import (
    Guarantee,
    attribution_recovery_error,
    completeness,
    evaluate,
    exact_induced_recovery,
    exact_original_recovery,
    exact_reconstruction,
    heldout_recovery,
    localization_errors,
)
from .fitting import Scope, load_fit, save_fit
from .framework import Decomposition, Method, Realization
from .integrations import decompose, token_model

__all__ = [
    "heldout_recovery",
    "localization_errors",
    "Scope",
    "save_fit",
    "load_fit",
    "Method",
    "Realization",
    "Parameter",
    "Decomposition",
    "decompose",
    "token_model",
    "Guarantee",
    "exact_reconstruction",
    "exact_induced_recovery",
    "exact_original_recovery",
    "attribution_recovery_error",
    "completeness",
    "evaluate",
]
