"""ProtoPNet at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import (
    MaxHead,
    occurrence,
    relative_display,
)
from cxai.components.localization import AlignedDisplay
from cxai.components.model import Layer, ReferenceSum
from cxai.framework import Method
from cxai.spaces import Field, Space


class ProtoPNet(Method):
    """ProtoPNet.

    The head weights each prototype’s largest patch similarity. The displayed field
    retains the spatial variation of that similarity.

    Family: Unsupervised ante hoc

    Citation: <https://proceedings.neurips.cc/paper/2019/hash/adf7ee2dcf142b0e11888e72b43fcb75-Abstract.html>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Field(Space.NONNEGATIVE)

    extractor = Parameter(Callable)
    g = Parameter(MaxHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = occurrence
    ell = AlignedDisplay(relative_display)
    phi = g.terms
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)

    def __init__(self, extractor: Callable, g: MaxHead):
        super().__init__(extractor=extractor, g=g)
