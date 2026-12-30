"""AxBench difference-in-means sequence detection, https://arxiv.org/abs/2501.17148."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import Parameter
from cxai.components.localization import Aggregate, BlockDisplay
from cxai.components.model import Layer
from cxai.components.spatial import spatial_max
from cxai.components.vector import AffineProbes, Suffix
from cxai.framework import Realization
from cxai.spaces import Field, Space

Prefix = TypeVar("Prefix")
X: TypeAlias = Annotated[Prefix, Space.TEXT, "nonempty token prefix of length T"]
Z: TypeAlias = Annotated[Tensor, Field(Space.VECTOR), "all token states (T, d)"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected next-token logit, scalar ()"]
V: TypeAlias = Annotated[
    Tensor, Field(Space.REAL), "one concept response per token (T,)"
]
W: TypeAlias = Annotated[Tensor, V, "token-by-concept responses (T, k)"]


class AxBenchDiM(Realization[X, Z, Y, W]):
    """AxBench DiM.

    Project each token state on the normalized difference between positive and
    comparison means. The maximum over tokens is a native score.

    Family: Supervised post hoc

    Citation: <https://arxiv.org/abs/2501.17148>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    probes = Parameter(AffineProbes)
    h = Layer(extractor)
    g = Suffix(head)
    k = probes.k
    pi = probes.probe

    @classmethod
    def from_means(cls, extractor, head, positive, comparison):
        """Use one difference of means per concept, with zero intercepts."""
        if positive.shape != comparison.shape or positive.ndim != 2:
            raise ValueError("expected matching concept × feature mean matrices")
        probes = AffineProbes(positive - comparison, positive.new_zeros(len(positive)))
        return cls(extractor, head, probes)

    alpha_native = partial(spatial_max, dim=0)
    sigma_native = Aggregate(alpha_native)
    ell_native = BlockDisplay(identity)
