"""ProtGNN at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.framework import Method
from cxai.spaces import Space


class ProtGNN(Method):
    """ProtGNN.

    The classifier reads graph similarities to learned prototypes. Each similarity
    forms one concept block.

    Family: Unsupervised ante hoc

    Citation: <https://ojs.aaai.org/index.php/AAAI/article/view/20898>
    """

    X = Space.GRAPH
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
