"""HybridPCBM at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import coordinate
from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "named coordinates followed by original embedding"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "named scalar projection"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (named scalar projection)"
]


class HybridPCBM(Realization[X, Z, Y, W]):
    def __init__(self, h, head, k):
        super().__init__(**product(h, head, k, pi=coordinate))
