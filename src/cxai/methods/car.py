"""CAR at the fitted inference decomposition."""

from collections.abc import Callable

import torch
from torch import Tensor

from cxai.components.definitions import Parameter
from cxai.components.detectors import KernelProbe, density_sensitivity
from cxai.components.model import Layer
from cxai.components.rules import detector_ig
from cxai.components.vector import Suffix, positive_decision, score_gradient
from cxai.framework import Method
from cxai.spaces import Space


class CAR(Method):
    """CAR.

    A kernel classifier determines presence. Relevance compares the score gradient
    with a density difference gradient. Integrated gradients localize that density
    difference from a zero image.

    Family: Supervised post hoc

    Citation: <http://www.proceedings.com/068431-0188.html>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.VECTOR
    Vi = Space.REAL

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    probe = Parameter(KernelProbe)
    positive = Parameter(Tensor)
    negative = Parameter(Tensor)
    h = Layer(extractor)
    g = Suffix(head)

    def __init__(
        self,
        extractor: Callable,
        head: Callable,
        probe: KernelProbe,
        positive: Tensor,
        negative: Tensor,
    ):
        super().__init__(
            extractor=extractor,
            head=head,
            probe=probe,
            positive=positive,
            negative=negative,
            bound=dict(ell_native=self.ell_native, r_native=self.r_native),
        )

    def k(self):
        return len(self.positive)

    pi = probe.probe
    sigma = positive_decision

    def density(self, z, i):
        return (
            self.probe.kernel(z, self.positive[i]).mean()
            - self.probe.kernel(z, self.negative[i]).mean()
        )

    def detector_map(self, x, i, reference):
        return detector_ig(lambda v: self.density(self.h(v), i), x, reference)

    def ell_native(self, x, i):
        return self.detector_map(x, i, torch.zeros_like(x)).sum(-1)

    def r_native(self, x):
        z = self.latent(x)
        directions = torch.stack(
            [score_gradient(lambda v: self.density(v, i), z) for i in range(self.k)]
        )
        return density_sensitivity(score_gradient(self.g, z), directions)
