"""Model and relevance constructions independent of the numerical backend."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Generic, TypeVar

from cxai.catalogue.definitions import construction, realization

X = TypeVar("X")
Z = TypeVar("Z")


@construction(
    "layer-extractor",
    "LAY",
    "Latent layer",
    expression=r"$h=F_\ell$",
)
@dataclass(frozen=True)
class Layer(Generic[X, Z]):
    """Read the selected layer of a supplied model."""

    extract: Callable[[X], Z]

    def __call__(self, x: X) -> Z:
        return self.extract(x)


@construction(
    "relevance-from-attribution",
    "rΦ",
    "Relevance from attribution",
    expression=r"$r_i(x)=\tau_i(\Phi(C(x)))$",
)
def relevance_from_attribution(w, phi, tau):
    """Apply the relevance activation to the attribution for the given concept representation."""
    return tau(phi(w))


@construction(
    "recovery-sum",
    "RS",
    "Sum of concept contributions with a reference score",
    attribution=r"$\mathbb R$",
    range=r"$\mathbb R$",
    expression=r"$b+\sum_i a_i$",
)
def reference_sum(contributions, *, reference=0):
    """Add the reference score to the sum of scalar concept contributions."""
    return reference + contributions.sum()


@realization(reference_sum)
@dataclass(frozen=True)
class ReferenceSum:
    """Recover a scalar by adding the fixed reference exactly once."""

    reference: float

    def __call__(self, contributions):
        return reference_sum(contributions, reference=self.reference)


def reference_sum_at(score, reference):
    """Fix the offset of RS by evaluating the score at the specified reference."""
    return partial(reference_sum, reference=score(reference))


@construction(
    "recovery-max",
    "MAX",
    "Maximum contribution",
    attribution=r"$\mathbb R$",
    range=r"$\mathbb R$",
    expression=r"$\max_i a_i$",
)
def maximum_recovery(contributions):
    """Recover a scalar by taking the maximum over concept contributions."""
    return max(contributions)
