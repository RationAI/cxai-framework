"""HUMCD at the fitted inference decomposition."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead
from cxai.catalogue.definitions import OnInputs, Parameter, realization
from cxai.catalogue.detectors import (
    component_terms,
    on_support,
)
from cxai.catalogue.dictionaries import Subspaces
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.framework import Realization

X: TypeAlias = Annotated[
    tuple[Tensor, Tensor], "MSK", "RGB image and a designated segment mask"
]
Z: TypeAlias = Annotated[Tensor, "VEC", "pooled masked-segment feature vector"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "Hi", "one ambient component vector"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one ambient component vector)"
]


class HUMCD(Realization[X, Z, Y, W]):
    """HU-MCD.

    Reference:
        https://arxiv.org/abs/2503.18629

    Family:
        Unsupervised post hoc

    Description:
        Project a masked image state into subspaces plus a residual. The concept and
        contribution maps use the supplied mask.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)
    subspaces = Parameter(Subspaces)
    h = Layer(extractor)
    k = subspaces.k
    E = subspaces.encode
    D = subspaces.decode
    phi = partial(component_terms, weight=g.weight)
    rho = ReferenceSum(g.bias)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))
    ell_native = OnInputs(
        on_support, lambda self, x, i: (x[1], self.representations(x)[..., i].norm())
    )

    @realization(on_support)
    def ell_attr(self, x):
        return x[1][..., None] * self.attributions(x)
