"""LaBo at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead, identity
from cxai.catalogue.definitions import Parameter
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import identity_readout
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "vector of image and text embedding dot products"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "R", "image and text embedding dot product"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (image and text embedding dot product)",
]


class LaBo(Realization[X, Z, Y, W]):
    """LaBo.

    Reference:
        https://arxiv.org/abs/2211.11158

    Family:
        Supervised ante hoc

    Description:
        An affine classifier reads a vector of similarities to textual concepts. Each
        similarity is a native score.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
