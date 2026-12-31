"""GraphCBM at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import on_support
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.framework import Method
from cxai.spaces import Space


class GraphCBM(Method):
    """Graph CBM.

    The graph classifier uses concept scores. A separate support function returns
    the union of matching rooted subtrees for each concept.

    Family: Supervised ante hoc

    Citation: <https://arxiv.org/abs/2603.02025v1>
    """

    X = Space.GRAPH
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Space.REAL

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    occurrence_support = Parameter(Callable)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    ell = OnInputs(on_support, lambda self, x, i: (self.occurrence_support(x, i), 1))

    def __init__(
        self, extractor: Callable, g: AffineHead, occurrence_support: Callable
    ):
        super().__init__(
            extractor=extractor, g=g, occurrence_support=occurrence_support
        )
