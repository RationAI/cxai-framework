"""GraphCBM at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import on_support
from cxai.datasets.graphs import Graph
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Graph, "finite labelled graph"]
Z: TypeAlias = Annotated[Tensor, "predicted subtree frequency coordinates"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one predicted coordinate"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one predicted coordinate)"
]


class GraphCBM(Method[X, Z, Y, W]):
    def __init__(self, h, head, occurrence_support):
        # The union of matching rooted subtree supports is separate from the GNN prediction.
        ell = OnInputs(on_support, lambda graph, i: (occurrence_support(graph, i), 1))
        super().__init__(**bottleneck(h, head, len(head.weight), ell=ell))
