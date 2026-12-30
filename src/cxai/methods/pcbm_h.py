"""HybridPCBM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead, coordinate
from cxai.catalogue.definitions import Parameter
from cxai.catalogue.model import Layer
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, "AUX", "named coordinates followed by original embedding"
]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "R", "named scalar projection"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (named scalar projection)"
]


class HybridPCBM(Realization[X, Z, Y, W]):
    """PCBM-h.

    Reference:
        https://openreview.net/forum?id=nA5AZ8CEyow

    Family:
        Supervised ante hoc

    Description:
        The classifier reads both the concept projections and an auxiliary vector. Only
        the first k coordinates are concept blocks.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)
    k = Parameter(int)
    h = Layer(extractor)
    pi = coordinate

    def validate_parameters(self):
        if not 0 < self.k < self.g.k:
            raise ValueError(
                "expect concept coordinates followed by auxiliary features"
            )
