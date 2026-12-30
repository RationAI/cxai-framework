"""SelectiveCBM at the fitted inference decomposition."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead, identity
from cxai.catalogue.definitions import Compose, Parameter
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.tokens import absolute_terms, class_terms
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "rectified similarity excesses"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "N", "one nonnegative excess"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one nonnegative excess)"
]


class SelectiveCBM(Realization[X, Z, Y, W]):
    """Selective CBM.

    Reference:
        https://openreview.net/forum?id=PMO30TLI4l

    Family:
        Unsupervised ante hoc

    Description:
        An affine head scores the selected concept coordinates. The native importance
        takes absolute values of the signed class terms.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    phi = partial(class_terms, weights=g.weight)
    rho = ReferenceSum(g.bias)
    r_native = Compose(absolute_terms, Compose(phi, h))
