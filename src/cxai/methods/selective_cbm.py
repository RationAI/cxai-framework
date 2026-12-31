"""SelectiveCBM at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.attribution import AffineTerms
from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.model import Layer, ReferenceSum
from cxai.components.positions import identity_readout
from cxai.components.tokens import absolute_terms
from cxai.framework import Method
from cxai.spaces import Space


class SelectiveCBM(Method):
    """Selective CBM.

    An affine head scores the selected concept coordinates. The native importance
    takes absolute values of the signed class terms.

    Family: Unsupervised ante hoc

    Citation: <https://openreview.net/forum?id=PMO30TLI4l>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Space.NONNEGATIVE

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
