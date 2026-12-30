"""CBMZero at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.attribution import AffineSum, AffineTerms
from cxai.components.channels import AffineHead
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.dictionaries import (
    LeftInverse,
)
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Space.VECTOR, "original feature vector"]
Y: TypeAlias = Annotated[
    Tensor, Space.CENTERED_LOGIT, "selected logit minus mean logit"
]
V: TypeAlias = Annotated[Tensor, Space.REAL, "one affine concept coordinate"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one affine concept coordinate)"
]


class CBMZero(Realization[X, Z, Y, W]):
    """CBM-zero.

    Center the selected logit across classes. A full-column-rank affine encoder
    admits a left inverse. The concept weights and offset include the effect of
    this inverse.

    Family: Supervised post hoc

    Citation: <https://proceedings.mlr.press/v280/wang25b.html>
    """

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

    @classmethod
    def from_classifier(cls, h, encoder, class_weights, class_bias, y):
        head = AffineHead(
            class_weights[y] - class_weights.mean(0), class_bias[y] - class_bias.mean()
        )
        return cls(h, encoder, head)
