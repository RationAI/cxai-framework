"""HUMCD at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.attribution import AffineTerms
from cxai.components.channels import AffineHead
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import (
    on_support,
)
from cxai.components.dictionaries import Subspaces
from cxai.components.model import Layer, ReferenceSum
from cxai.framework import Method
from cxai.spaces import Space


class HUMCD(Method):
    """HU-MCD.

    Project a masked image state into subspaces plus a residual. The concept and
    contribution maps use the supplied mask.

    Family: Unsupervised post hoc

    Citation: <https://arxiv.org/abs/2503.18629>
    """

    X = Space.MASKED_IMAGE
    Y = Space.LOGIT
    Z = Space.VECTOR
    Vi = Space.SUBSPACE

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)
    subspaces = Parameter(Subspaces)
    h = Layer(extractor)
    k = subspaces.k
    E = subspaces.encode
    D = subspaces.decode
    phi = AffineTerms(g, D)
    rho = ReferenceSum(g.bias)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))
    ell_native = OnInputs(
        on_support, lambda self, x, i: (x[1], self.representations(x)[..., i].norm())
    )

    def __init__(self, extractor: Callable, g: AffineHead, subspaces: Subspaces):
        super().__init__(
            extractor=extractor,
            g=g,
            subspaces=subspaces,
            bound=dict(ell_attr=self.ell_attr),
        )

    def ell_attr(self, x):
        return x[1][..., None] * self.attributions(x)
