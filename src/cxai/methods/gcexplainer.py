"""Node classification with GCExplainer, https://arxiv.org/abs/2107.11889."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.catalogue.cluster import NearestCentre
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.spatial import stack_concepts
from cxai.catalogue.vector import Suffix
from cxai.framework import Decomposition
from cxai.realization import Realization

PointedGraph = TypeVar("PointedGraph")
X: TypeAlias = Annotated[PointedGraph, "graph with a designated node"]
Z: TypeAlias = Annotated[Tensor, "final state of the designated node (d,)"]
Y: TypeAlias = Annotated[Tensor, "selected node-class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "binary membership in one cluster, scalar ()"]
W: TypeAlias = Annotated[Tensor, "one-hot cluster membership (k,)"]


class GCExplainer(Realization[X, Z, Y, W]):
    """Explain one node's scalar score using fitted clusters of final node states."""

    def __init__(self, h: Callable[[X], Z], head: Callable[[Z], Y], *, centres: Tensor):
        self.membership = NearestCentre(centres)
        super().__init__(
            model=Decomposition(Layer(h), Suffix(head)),
            k=len(centres),
            pi=self.membership.probe,
            sigma=identity_readout,
            collect=partial(stack_concepts, like=centres),
            split=lambda w: w.unbind(-1),
        )
