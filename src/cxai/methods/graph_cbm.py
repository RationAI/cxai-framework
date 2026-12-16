"""GraphCBM at the fitted inference decomposition."""

from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import on_support
from cxai.catalogue.positions import identity_readout
from cxai.methods._parts import bottleneck
from cxai.realization import Realization

Graph = TypeVar("Graph")
X: TypeAlias = Annotated[Graph, "finite labelled graph"]
Z: TypeAlias = Annotated[Tensor, "predicted subtree frequency coordinates"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one predicted coordinate"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one predicted coordinate)"
]


class GraphCBM(Realization[X, Z, Y, W]):
    def __init__(self, h, head, occurrence_support):
        # The union of matching rooted subtree supports is separate from the GNN prediction.
        ell = OnInputs(on_support, lambda graph, i: (occurrence_support(graph, i), 1))
        super().__init__(
            **bottleneck(
                h, head, len(head.weight), native_activation=identity_readout, ell=ell
            )
        )
