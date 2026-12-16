"""ProtGNN at the fitted inference decomposition."""

from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.catalogue.positions import identity_readout
from cxai.methods._parts import bottleneck
from cxai.realization import Realization

Graph = TypeVar("Graph")
X: TypeAlias = Annotated[Graph, "finite labelled graph"]
Z: TypeAlias = Annotated[Tensor, "vector of graph to prototype similarities"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "graph to prototype similarity"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (graph to prototype similarity)"
]


class ProtGNN(Realization[X, Z, Y, W]):
    def __init__(self, h, head):
        """Supply the fitted concept layer and its affine class head."""
        super().__init__(
            **bottleneck(h, head, len(head.weight), native_activation=identity_readout)
        )
