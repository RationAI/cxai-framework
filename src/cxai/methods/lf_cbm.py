"""LFCBM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.attribution import AffineTerms
from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.model import Layer, ReferenceSum
from cxai.components.positions import identity_readout
from cxai.components.tokens import absolute_terms
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "vector of standardized concept projections"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "standardized concept projection"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (standardized concept projection)"
]


class LFCBM(Realization[X, Z, Y, W]):
    """LF-CBM.

    The head reads concept scores. Native relevance uses absolute class terms,
    while the attribution preserves their signs.

    Family: Supervised ante hoc

    Citation: <https://arxiv.org/abs/2304.06129>
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    phi = AffineTerms(g, D)
    rho = ReferenceSum(g.bias)
    r_native = Compose(absolute_terms, Compose(phi, h))
