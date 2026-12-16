"""PCBM at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.methods._parts import bottleneck
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "vector of concept direction projections"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "concept direction projection"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (concept direction projection)"
]


class PCBM(Realization[X, Z, Y, W]):
    def __init__(self, h, head):
        """Supply the fitted concept layer and its affine class head."""
        super().__init__(**bottleneck(h, head, len(head.weight)))
