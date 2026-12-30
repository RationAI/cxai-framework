"""Node classification with GCExplainer, https://arxiv.org/abs/2107.11889."""

from collections.abc import Callable
from functools import cached_property
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.components.cluster import NearestCentre
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Space

PointedGraph = TypeVar("PointedGraph")
X: TypeAlias = Annotated[PointedGraph, Space.GRAPH, "graph with a designated node"]
Z: TypeAlias = Annotated[
    Tensor, Space.VECTOR, "final state of the designated node (d,)"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected node-class logit, scalar ()"]
V: TypeAlias = Annotated[
    Tensor, Space.BINARY, "binary membership in one cluster, scalar ()"
]
W: TypeAlias = Annotated[Tensor, V, "one-hot cluster membership (k,)"]


class GCExplainer(Realization[X, Z, Y, W]):
    """GCExplainer.

    Explain a selected node score through membership in the nearest cluster of node
    states.

    Family: Unsupervised post hoc

    Citation: <https://arxiv.org/abs/2107.11889>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    centres = Parameter(Tensor)
    h = Layer(extractor)
    g = Suffix(head)

    @cached_property
    def membership(self):
        return NearestCentre(self.centres)

    def k(self):
        return len(self.membership.centres)

    def pi(self, z, i):
        return self.membership.probe(z, i)

    sigma = identity_readout
