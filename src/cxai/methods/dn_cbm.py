"""DNCBM at the fitted inference decomposition."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead, identity
from cxai.catalogue.definitions import Compose, Parameter
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.tokens import class_terms
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "vector of rectified sparse coefficients"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "N", "rectified sparse coefficient"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (rectified sparse coefficient)"
]


class DNCBM(Realization[X, Z, Y, W]):
    """DN-CBM.

    Reference:
        https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09973.pdf

    Family:
        Unsupervised ante hoc

    Description:
        Each concept is a rectified sparse coefficient. The selected class row weights
        these coefficients and adds its intercept once.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    phi = partial(class_terms, weights=g.weight)
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
