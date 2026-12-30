"""DNCBM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.attribution import AffineTerms
from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.model import Layer, ReferenceSum
from cxai.components.positions import identity_readout
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "vector of rectified sparse coefficients"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.NONNEGATIVE, "rectified sparse coefficient"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (rectified sparse coefficient)"
]


class DNCBM(Realization[X, Z, Y, W]):
    """DN-CBM.

    Each concept is a rectified sparse coefficient. The selected class row weights
    these coefficients and adds its intercept once.

    Family: Unsupervised ante hoc

    Citation: <https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09973.pdf>
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    phi = AffineTerms(g, D)
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
