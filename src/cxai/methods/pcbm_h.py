"""HybridPCBM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import AffineHead, coordinate
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, Space.WITH_CONTEXT, "named coordinates followed by original embedding"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "named scalar projection"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (named scalar projection)"
]


class HybridPCBM(Realization[X, Z, Y, W]):
    """PCBM-h.

    The classifier reads both the concept projections and an auxiliary vector. Only
    the first k coordinates are concept blocks.

    Family: Supervised ante hoc

    Citation: <https://openreview.net/forum?id=nA5AZ8CEyow>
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
