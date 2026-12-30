"""PCBM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead, identity
from cxai.catalogue.definitions import Parameter
from cxai.catalogue.model import Layer
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "vector of concept direction projections"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "R", "concept direction projection"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (concept direction projection)"
]


class PCBM(Realization[X, Z, Y, W]):
    """PCBM.

    Reference:
        https://openreview.net/forum?id=nA5AZ8CEyow

    Family:
        Supervised ante hoc

    Description:
        An affine classifier reads all concept projections. No bounded presence readout
        is specified.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
