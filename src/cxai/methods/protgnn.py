"""ProtGNN at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.framework import Realization
from cxai.spaces import Space

Graph = TypeVar("Graph")
X: TypeAlias = Annotated[Graph, Space.GRAPH, "finite labelled graph"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "vector of graph to prototype similarities"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "graph to prototype similarity"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (graph to prototype similarity)"
]


class ProtGNN(Realization[X, Z, Y, W]):
    """ProtGNN.

    The classifier reads graph similarities to learned prototypes. Each similarity
    forms one concept block.

    Family: Unsupervised ante hoc

    Citation: <https://ojs.aaai.org/index.php/AAAI/article/view/20898>
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
