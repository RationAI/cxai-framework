"""Appendix C construction for a localizator that factors through its representation."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Generic, TypeVar

from cxai.catalogue.definitions import construction

V = TypeVar("V")
Field = TypeVar("Field")


@construction("activation-from-localization", "αᵢ ∘ mᵢ", "Activation from localization")
@dataclass(frozen=True)
class ActivationFromLocalization(Generic[V, Field]):
    """Apply the chosen aggregator to the localization displayed from one representation."""

    display: Callable[[V], Field]
    aggregate: Callable[[Field], float]

    def __call__(self, v: V, i: int | None = None) -> float:
        # The same rule applies to each concept's block.
        return self.aggregate(self.display(v))

    def with_aggregator(self, alpha: Callable[[Field], float]):
        return replace(self, aggregate=alpha)


def activation_from_localization(
    display: Callable[[V], Field], aggregate: Callable[[Field], float]
) -> ActivationFromLocalization[V, Field]:
    """When ℓ_i = display ∘ C_i, choose σ_i = aggregate ∘ display."""
    return ActivationFromLocalization(display, aggregate)
