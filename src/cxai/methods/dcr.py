"""DCR at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import identity
from cxai.catalogue.definitions import Compose, Parameter
from cxai.catalogue.detectors import LastCoordinate, RuleGate
from cxai.catalogue.model import Layer
from cxai.catalogue.rules import Minimum
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "embeddings and predicted truth degrees (m+1,k)"]
Y: TypeAlias = Annotated[Tensor, "I", "selected class truth degree in [0,1]"]
V: TypeAlias = Annotated[Tensor, "B", "embedding followed by truth degree"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (embedding followed by truth degree)",
]


class DCR(Realization[X, Z, Y, W]):
    r"""Deep Concept Reasoner.

    Reference:
        https://proceedings.mlr.press/v202/barbiero23a.html

    Family:
        Supervised ante hoc

    Description:
        DCR keeps each embedding and its predicted truth degree.
        Supply a fitted embedding extractor, the concept count and a class-specific rule gate.
        For literal truth $l_i$ and class gate $q_i$, the inferred terms are
        $\Phi_i=\max(1-q_i,l_i)$. The same rule predicts $\min_i\Phi_i$.
        The optional indicator marks all minimizing literals, including ties. It differs from the gate.
    """

    h = Parameter(Layer)
    k = Parameter(int)
    rule = Parameter(RuleGate)

    g = rule.predict
    E = D = identity
    sigma = LastCoordinate()
    r = Compose(rule, h)
    phi = rule.literals
    rho = Minimum()
