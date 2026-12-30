"""ACE at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import density_sensitivity
from cxai.components.model import Layer
from cxai.components.rules import union
from cxai.components.vector import (
    AffineProbes,
    Suffix,
    positive_sensitivity,
    score_gradient,
)
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Space.VECTOR, "whole-image latent vector"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "signed separator score"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (signed separator score)"
]


class ACE(Realization[X, Z, Y, W]):
    """ACE.

    Use fitted segment separators to measure class sensitivity. The reviewed
    localization requires a segment assignment function for each input.

    Family: Unsupervised post hoc

    Citation: <https://proceedings.neurips.cc/paper/2019/hash/77d2afcb31f6493e350fca61764efb9a-Abstract.html>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    separators = Parameter(AffineProbes)
    segments = Parameter(Callable)
    h = Layer(extractor)
    g = Suffix(head)

    k = separators.k
    pi = separators.probe
    r_native = OnInputs(
        density_sensitivity,
        lambda self, x: (
            score_gradient(self.g, self.latent(x)),
            self.separators.directions,
        ),
    )
    r = OnInputs(
        positive_sensitivity,
        lambda self, x: (
            self.separators.directions @ score_gradient(self.g, self.latent(x)),
        ),
    )
    ell = OnInputs(union, lambda self, x, i: (self.segments(x, i),))
