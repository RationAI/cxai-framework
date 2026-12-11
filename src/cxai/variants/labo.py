"""LaBo at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "vector of image and text embedding dot products"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "image and text embedding dot product"]
W: TypeAlias = Annotated[
    Tensor,
    "product of k blocks on the final axis (image and text embedding dot product)",
]


class LaBo(Method[X, Z, Y, W]):
    def __init__(self, h, head):
        """Supply the fitted concept layer and its affine class head."""
        super().__init__(**bottleneck(h, head, len(head.weight)))
