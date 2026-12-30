"""LaBo at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "vector of image and text embedding dot products"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "image and text embedding dot product"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (image and text embedding dot product)",
]


class LaBo(Realization[X, Z, Y, W]):
    """LaBo.

    An affine classifier reads a vector of similarities to textual concepts. Each
    similarity is a native score.

    Family: Supervised ante hoc

    Citation: <https://arxiv.org/abs/2211.11158>
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
