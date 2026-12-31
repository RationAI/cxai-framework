"""Concept-logit bottleneck of Koh et al. (2020), https://proceedings.mlr.press/v119/koh20a.html."""

from collections.abc import Callable

from cxai.components.channels import AffineHead, identity, sigmoid
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.framework import Method
from cxai.spaces import Space


class CBMLogits(Method):
    """CBM joint.

    The affine classifier consumes concept logits. Applying a sigmoid to each logit
    gives its reported presence.

    Family: Supervised ante hoc

    Citation: <https://proceedings.mlr.press/v119/koh20a.html>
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
    sigma = sigmoid

    def __init__(self, extractor: Callable, g: AffineHead):
        super().__init__(extractor=extractor, g=g)
