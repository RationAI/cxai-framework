"""LaBo at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.framework import Method
from cxai.spaces import Space


class LaBo(Method):
    """LaBo.

    An affine classifier reads a vector of similarities to textual concepts. Each
    similarity is a native score.

    Family: Supervised ante hoc

    Citation: <https://arxiv.org/abs/2211.11158>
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
    sigma_native = identity_readout

    def __init__(self, extractor: Callable, g: AffineHead):
        super().__init__(extractor=extractor, g=g)
