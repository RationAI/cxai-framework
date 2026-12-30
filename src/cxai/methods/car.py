"""CAR at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.components.definitions import Parameter
from cxai.components.detectors import KernelProbe, density_sensitivity
from cxai.components.model import Layer
from cxai.components.rules import detector_ig
from cxai.components.vector import Suffix, positive_decision, score_gradient
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Space.VECTOR, "whole-image latent vector"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "signed kernel decision score"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (signed kernel decision score)"
]


class CAR(Realization[X, Z, Y, W]):
    """CAR.

    A kernel classifier determines presence. Relevance compares the score gradient
    with a density difference gradient. Integrated gradients localize that density
    difference from a zero image.

    Family: Supervised post hoc

    Citation: <http://www.proceedings.com/068431-0188.html>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    probe = Parameter(KernelProbe)
    positive = Parameter(Tensor)
    negative = Parameter(Tensor)
    h = Layer(extractor)
    g = Suffix(head)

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
