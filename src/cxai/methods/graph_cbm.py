"""GraphCBM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import on_support
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.framework import Realization
from cxai.spaces import Space

Graph = TypeVar("Graph")
X: TypeAlias = Annotated[Graph, Space.GRAPH, "finite labelled graph"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "predicted subtree frequency coordinates"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "one predicted coordinate"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one predicted coordinate)"
]


class GraphCBM(Realization[X, Z, Y, W]):
    """Graph CBM.

    The graph classifier uses concept scores. A separate support function returns
    the union of matching rooted subtrees for each concept.

    Family: Supervised ante hoc

    Citation: <https://arxiv.org/abs/2603.02025v1>
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    occurrence_support = Parameter(Callable)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    ell = OnInputs(on_support, lambda self, x, i: (self.occurrence_support(x, i), 1))
