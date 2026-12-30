"""CBMZero at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead
from cxai.catalogue.definitions import OnInputs, Parameter
from cxai.catalogue.dictionaries import (
    InverseSum,
    InverseTerms,
    LeftInverse,
)
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import identity_readout
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "VEC", "original feature vector"]
Y: TypeAlias = Annotated[Tensor, "CLOG", "selected logit minus mean logit"]
V: TypeAlias = Annotated[Tensor, "R", "one affine concept coordinate"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one affine concept coordinate)"
]


class CBMZero(Realization[X, Z, Y, W]):
    """CBM-zero.

    Reference:
        https://proceedings.mlr.press/v280/wang25b.html

    Family:
        Supervised post hoc

    Description:
        Center the selected logit across classes. A full-column-rank affine encoder
        admits a left inverse. The concept weights and offset include the effect of
        this inverse.
    """

    extractor = Parameter(Callable)
    encoder = Parameter(LeftInverse)
    g = Parameter(AffineHead)
    h = Layer(extractor)
    k = encoder.k
    E = encoder.encode
    D = encoder.decode
    sigma_native = identity_readout
    phi = InverseTerms(encoder, g)
    rho = InverseSum(encoder, g)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))

    @classmethod
    def from_classifier(cls, h, encoder, class_weights, class_bias, y):
        head = AffineHead(
            class_weights[y] - class_weights.mean(0), class_bias[y] - class_bias.mean()
        )
        return cls(h, encoder, head)
