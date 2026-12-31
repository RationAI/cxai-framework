"""CBMZero at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.attribution import AffineSum, AffineTerms
from cxai.components.channels import AffineHead
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.dictionaries import (
    LeftInverse,
)
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.framework import Method
from cxai.spaces import Space


class CBMZero(Method):
    """CBM-zero.

    Center the selected logit across classes. A full-column-rank affine encoder
    admits a left inverse. The concept weights and offset include the effect of
    this inverse.

    Family: Supervised post hoc

    Citation: <https://proceedings.mlr.press/v280/wang25b.html>
    """

    X = Space.IMAGE
    Y = Space.CENTERED_LOGIT
    Z = Space.VECTOR
    Vi = Space.REAL

    extractor = Parameter(Callable)
    encoder = Parameter(LeftInverse)
    g = Parameter(AffineHead)
    h = Layer(extractor)
    k = encoder.k
    E = encoder.encode
    D = encoder.decode
    sigma_native = identity_readout
    phi = AffineTerms(g, D)
    rho = AffineSum(g, D)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))

    def __init__(self, extractor: Callable, encoder: LeftInverse, g: AffineHead):
        super().__init__(extractor=extractor, encoder=encoder, g=g)

    @classmethod
    def from_classifier(cls, h, encoder, class_weights, class_bias, y):
        head = AffineHead(
            class_weights[y] - class_weights.mean(0), class_bias[y] - class_bias.mean()
        )
        return cls(h, encoder, head)
