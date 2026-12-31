"""HybridPCBM at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import AffineHead, coordinate
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.framework import Method
from cxai.spaces import Space


class HybridPCBM(Method):
    """PCBM-h.

    The classifier reads both the concept projections and an auxiliary vector. Only
    the first k coordinates are concept blocks.

    Family: Supervised ante hoc

    Citation: <https://openreview.net/forum?id=nA5AZ8CEyow>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.WITH_CONTEXT
    Vi = Space.REAL

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)
    k = Parameter(int)
    h = Layer(extractor)
    pi = coordinate

    def __init__(self, extractor: Callable, g: AffineHead, k: int):
        super().__init__(extractor=extractor, g=g, k=k)

    def validate_parameters(self):
        if not 0 < self.k < self.g.k:
            raise ValueError(
                "expect concept coordinates followed by auxiliary features"
            )
