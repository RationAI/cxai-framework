"""HybridPCBM at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.channels import coordinate
from cxai.variants._parts import product

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "named coordinates followed by original embedding"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "named scalar projection"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (named scalar projection)"
]


class HybridPCBM(Method[X, Z, Y, W]):
    def __init__(self, h, head, k):
        super().__init__(**product(h, head, k, pi=coordinate))
