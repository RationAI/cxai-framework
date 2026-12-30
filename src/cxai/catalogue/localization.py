"""Example construction for a localizator that factors through its representation."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from cxai.catalogue.definitions import construction

V = TypeVar("V")
Field = TypeVar("Field")


@construction(
    "activation-from-localization",
    "αᵢ ∘ mᵢ",
    "Activation from localization",
    expression=r"$\sigma_i(v_i)=\alpha_i(m_i(v_i))$",
)
@dataclass(frozen=True)
class ActivationFromLocalization(Generic[V, Field]):
    """Apply the chosen aggregator to the localization displayed from one representation."""

    display: Callable[[V], Field]
    aggregate: Callable[[Field], float]

    def __call__(self, v: V, i: int | None = None) -> float:
        # The same rule applies to each concept's block.
        return self.aggregate(self.display(v))
