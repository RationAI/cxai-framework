"""AxBench difference-in-means sequence detection, https://arxiv.org/abs/2501.17148."""

from collections.abc import Callable
from functools import cached_property, partial
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.catalogue.definitions import OnInputs, Parameter, realization
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import position_response
from cxai.catalogue.spatial import spatial_max
from cxai.catalogue.vector import AffineProbes, Suffix
from cxai.framework import Realization

Prefix = TypeVar("Prefix")
X: TypeAlias = Annotated[Prefix, "TXT", "nonempty token prefix of length T"]
Z: TypeAlias = Annotated[Tensor, "VECG", "all token states (T, d)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected next-token logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "RG", "one concept response per token (T,)"]
W: TypeAlias = Annotated[Tensor, V, "token-by-concept responses (T, k)"]


class AxBenchDiM(Realization[X, Z, Y, W]):
    """AxBench DiM.

    Reference:
        https://arxiv.org/abs/2501.17148

    Family:
        Supervised post hoc

    Description:
        Project each token state on the normalized difference between positive and
        comparison means. The maximum over tokens is a native score.
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    positive = Parameter(Tensor)
    comparison = Parameter(Tensor)
    h = Layer(extractor)
    g = Suffix(head)

    @cached_property
    def probes(self):
        if self.positive.shape != self.comparison.shape or self.positive.ndim != 2:
            raise ValueError("expected matching concept × feature mean matrices")
        return AffineProbes(
            self.positive - self.comparison, self.positive.new_zeros(len(self.positive))
        )

    def k(self):
        return self.probes.k

    @realization(AffineProbes)
    def pi(self, z, i):
        return self.probes.probe(z, i)

    alpha_native = partial(spatial_max, dim=0)
    sigma_native = OnInputs(alpha_native, lambda self, v, i: (v,))
    ell_native = OnInputs(
        position_response, lambda self, x, i: (self.representations(x), i)
    )
