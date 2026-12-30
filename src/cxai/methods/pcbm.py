"""PCBM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "vector of concept direction projections"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "concept direction projection"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (concept direction projection)"
]


class PCBM(Realization[X, Z, Y, W]):
    """PCBM.

    An affine classifier reads all concept projections. No bounded presence readout
    is specified.

    Family: Supervised ante hoc

    Citation: <https://openreview.net/forum?id=nA5AZ8CEyow>
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
