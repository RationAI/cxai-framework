"""Model and relevance constructions independent of the numerical backend."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from cxai.catalogue.definitions import construction
from cxai.framework import Attribution

X = TypeVar("X")
Z = TypeVar("Z")


@construction("layer-extractor", "LAY", "Latent layer")
@dataclass(frozen=True)
class Layer(Generic[X, Z]):
    """Read the selected layer of a supplied model."""

    extract: Callable[[X], Z]

    def __call__(self, x: X) -> Z:
        return self.extract(x)


@construction("relevance-from-attribution", "rΦ", "Relevance from attribution")
def relevance_from_attribution(w, phi, tau):
    """Apply the relevance activation to the attribution for the given concept representation."""
    return Attribution(phi, tau).relevance(w)


@construction(
    "reference-sum", "SUM", "Sum of concept contributions with a reference score"
)
def reference_sum(contributions, *, reference=0):
    """Add the reference score to the sum of scalar concept contributions."""
    return reference + contributions.sum()
