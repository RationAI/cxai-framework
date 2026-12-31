"""LFCBM at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.attribution import AffineTerms
from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.model import Layer, ReferenceSum
from cxai.components.positions import identity_readout
from cxai.components.tokens import absolute_terms
from cxai.framework import Method
from cxai.spaces import Space


class LFCBM(Method):
    """LF-CBM.

    The head reads concept scores. Native relevance uses absolute class terms,
    while the attribution preserves their signs.

    Family: Supervised ante hoc

    Citation: <https://arxiv.org/abs/2304.06129>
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
    phi = AffineTerms(g, D)
    rho = ReferenceSum(g.bias)
    r_native = Compose(absolute_terms, Compose(phi, h))

    def __init__(self, extractor: Callable, g: AffineHead):
        super().__init__(extractor=extractor, g=g)
