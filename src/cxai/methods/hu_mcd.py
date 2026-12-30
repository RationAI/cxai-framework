"""HUMCD at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.attribution import AffineTerms
from cxai.components.channels import AffineHead
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import (
    on_support,
)
from cxai.components.dictionaries import Subspaces
from cxai.components.model import Layer, ReferenceSum
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[
    tuple[Tensor, Tensor], Space.MASKED_IMAGE, "RGB image and a designated segment mask"
]
Z: TypeAlias = Annotated[Tensor, Space.VECTOR, "pooled masked-segment feature vector"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.SUBSPACE, "one ambient component vector"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one ambient component vector)"
]


class HUMCD(Realization[X, Z, Y, W]):
    """HU-MCD.

    Project a masked image state into subspaces plus a residual. The concept and
    contribution maps use the supplied mask.

    Family: Unsupervised post hoc

    Citation: <https://arxiv.org/abs/2503.18629>
    """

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

    def ell_attr(self, x):
        return x[1][..., None] * self.attributions(x)
