"""ProtGNN at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.datasets.graphs import Graph
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Graph, "finite labelled graph"]
Z: TypeAlias = Annotated[Tensor, "vector of graph to prototype similaritys"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "graph to prototype similarity"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (graph to prototype similarity)"
]


class ProtGNN(Method[X, Z, Y, W]):
    def __init__(self, h, head):
        """Supply the fitted concept layer and its affine class head."""
        super().__init__(**bottleneck(h, head, len(head.weight)))
