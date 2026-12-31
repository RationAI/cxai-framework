"""PCBM at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.framework import Method
from cxai.spaces import Space


class PCBM(Method):
    """PCBM.

    An affine classifier reads all concept projections. No bounded presence readout
    is specified.

    Family: Supervised ante hoc

    Citation: <https://openreview.net/forum?id=nA5AZ8CEyow>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Space.REAL

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity

    def __init__(self, extractor: Callable, g: AffineHead):
        super().__init__(extractor=extractor, g=g)
