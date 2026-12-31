"""CBMProbabilities at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Parameter
from cxai.components.detectors import Attributes
from cxai.components.positions import identity_readout
from cxai.framework import Method
from cxai.spaces import Space


class CBMProbabilities(Method):
    """CBM independent.

    The classifier consumes the predicted attribute probabilities directly.

    Family: Supervised ante hoc

    Citation: <https://proceedings.mlr.press/v119/koh20a.html>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Space.UNIT_INTERVAL

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Attributes(extractor)
    k = g.k
    E = D = identity
    sigma = identity_readout

    def __init__(self, extractor: Callable, g: AffineHead):
        super().__init__(extractor=extractor, g=g)
