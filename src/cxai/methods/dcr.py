"""DCR at the fitted inference decomposition."""

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import LastCoordinate, RuleGate
from cxai.components.model import Layer
from cxai.components.rules import Minimum
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Space


class DCR(Method):
    """DCR.

    DCR keeps each embedding and its predicted truth degree.
    Supply a fitted embedding extractor, the concept count and a class-specific rule gate.
    For literal truth t and class gate q, the inferred term is
    `max(1 - q, t)`. The prediction is the minimum over terms.
    The optional indicator marks all minimizing literals, including ties. It differs from the gate.

    Family: Supervised ante hoc

    Citation: <https://proceedings.mlr.press/v202/barbiero23a.html>
    """

    X = Space.IMAGE
    Y = Space.UNIT_INTERVAL
    Z = Space.CONCEPTS
    Vi = Space.EMBEDDING_AND_TRUTH

    h = Parameter(Layer)
    k = Parameter(int)
    rule = Parameter(RuleGate)

    E = D = identity
    sigma = LastCoordinate()
    r = Compose(rule, h)
    phi = rule.literals
    rho = Minimum()
    g = Suffix(Compose(rho, phi))

    def __init__(self, h: Layer, k: int, rule: RuleGate):
        super().__init__(h=h, k=k, rule=rule)
