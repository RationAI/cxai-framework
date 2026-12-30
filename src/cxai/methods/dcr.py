"""DCR at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import LastCoordinate, RuleGate
from cxai.components.model import Layer
from cxai.components.rules import Minimum
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "embeddings and predicted truth degrees (m+1,k)"
]
Y: TypeAlias = Annotated[
    Tensor, Space.UNIT_INTERVAL, "selected class truth degree in [0,1]"
]
V: TypeAlias = Annotated[
    Tensor, Space.EMBEDDING_AND_TRUTH, "embedding followed by truth degree"
]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (embedding followed by truth degree)",
]


class DCR(Realization[X, Z, Y, W]):
    """DCR.

    DCR keeps each embedding and its predicted truth degree.
    Supply a fitted embedding extractor, the concept count and a class-specific rule gate.
    For literal truth t and class gate q, the inferred term is
    `max(1 - q, t)`. The prediction is the minimum over terms.
    The optional indicator marks all minimizing literals, including ties. It differs from the gate.

    Family: Supervised ante hoc

    Citation: <https://proceedings.mlr.press/v202/barbiero23a.html>
    """

    h = Parameter(Layer)
    k = Parameter(int)
    rule = Parameter(RuleGate)

    E = D = identity
    sigma = LastCoordinate()
    r = Compose(rule, h)
    phi = rule.literals
    rho = Minimum()
    g = Suffix(Compose(rho, phi))
