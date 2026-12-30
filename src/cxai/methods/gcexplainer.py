"""Node classification with GCExplainer, https://arxiv.org/abs/2107.11889."""

from collections.abc import Callable
from functools import cached_property
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.catalogue.cluster import NearestCentre
from cxai.catalogue.definitions import Parameter, realization
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

PointedGraph = TypeVar("PointedGraph")
X: TypeAlias = Annotated[PointedGraph, "GRAPH", "graph with a designated node"]
Z: TypeAlias = Annotated[Tensor, "VEC", "final state of the designated node (d,)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected node-class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "bit", "binary membership in one cluster, scalar ()"]
W: TypeAlias = Annotated[Tensor, V, "one-hot cluster membership (k,)"]


class GCExplainer(Realization[X, Z, Y, W]):
    """GCExplainer.

    Reference:
        https://arxiv.org/abs/2107.11889

    Family:
        Unsupervised post hoc

    Description:
        Explain a selected node score through membership in the nearest cluster of node
        states.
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

    @realization(NearestCentre)
    def pi(self, z, i):
        return self.membership.probe(z, i)

    sigma = identity_readout
