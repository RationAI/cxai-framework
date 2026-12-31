"""ACE at the fitted inference decomposition."""

from collections.abc import Callable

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
from cxai.framework import Method
from cxai.spaces import Space


class ACE(Method):
    """ACE.

    Use fitted segment separators to measure class sensitivity. The reviewed
    localization requires a segment assignment function for each input.

    Family: Unsupervised post hoc

    Citation: <https://proceedings.neurips.cc/paper/2019/hash/77d2afcb31f6493e350fca61764efb9a-Abstract.html>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.VECTOR
    Vi = Space.REAL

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

    def __init__(
        self,
        extractor: Callable,
        head: Callable,
        separators: AffineProbes,
        segments: Callable,
    ):
        super().__init__(
            extractor=extractor, head=head, separators=separators, segments=segments
        )
