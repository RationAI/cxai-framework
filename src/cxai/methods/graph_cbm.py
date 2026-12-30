"""GraphCBM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.catalogue.channels import AffineHead, identity
from cxai.catalogue.definitions import OnInputs, Parameter
from cxai.catalogue.detectors import on_support
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import identity_readout
from cxai.framework import Realization

Graph = TypeVar("Graph")
X: TypeAlias = Annotated[Graph, "GRAPH", "finite labelled graph"]
Z: TypeAlias = Annotated[Tensor, "W", "predicted subtree frequency coordinates"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "R", "one predicted coordinate"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one predicted coordinate)"
]


class GraphCBM(Realization[X, Z, Y, W]):
    """Graph CBM.

    Reference:
        https://arxiv.org/abs/2603.02025v1

    Family:
        Supervised ante hoc

    Description:
        The graph classifier uses concept scores. A separate support function returns
        the union of matching rooted subtrees for each concept.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    occurrence_support = Parameter(Callable)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    ell = OnInputs(on_support, lambda self, x, i: (self.occurrence_support(x, i), 1))
