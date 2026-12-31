"""Node classification with GCExplainer, https://arxiv.org/abs/2107.11889."""

from collections.abc import Callable
from functools import cached_property

from torch import Tensor

from cxai.components.cluster import NearestCentre
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Space


class GCExplainer(Method):
    """GCExplainer.

    Explain a selected node score through membership in the nearest cluster of node
    states.

    Family: Unsupervised post hoc

    Citation: <https://arxiv.org/abs/2107.11889>
    """

    X = Space.GRAPH
    Y = Space.LOGIT
    Z = Space.VECTOR
    Vi = Space.BINARY

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    centres = Parameter(Tensor)
    h = Layer(extractor)
    g = Suffix(head)

    def __init__(self, extractor: Callable, head: Callable, centres: Tensor):
        super().__init__(
            extractor=extractor, head=head, centres=centres, bound=dict(pi=self.pi)
        )

    @cached_property
    def membership(self):
        return NearestCentre(self.centres)

    def k(self):
        return len(self.membership.centres)

    def pi(self, z, i):
        return self.membership.probe(z, i)

    sigma = identity_readout
